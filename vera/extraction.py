"""
PDF extraction routines for the replication bot.
"""

from __future__ import annotations

import logging
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd
import pdfplumber

from .adaptive_extraction import extract_models_adaptive, MODEL_NAME_BLACKLIST
from .constants import (
    CANONICAL_METRICS,
    DATASET_ALIASES,
    FEATURE_SELECTION_ALIASES,
    METRIC_ALIASES,
    MODEL_ALIASES,
    SPLIT_PATTERNS,
)
from .config import (
    extract_hyperparameters,
    detect_preprocessing,
    compute_extraction_confidence,
    DEFAULT_HP_PATTERNS,
    DEFAULT_PREPROCESSING_PATTERNS,
)
from .utils import (
    TableExtraction,
    normalize_to_percentage,
    normalize_whitespace,
    slugify,
)

TITLE_PATTERN = re.compile(r"^[A-Z][A-Za-z0-9 :,\-\(\)]+$")
SAMPLE_SIZE_PATTERN = re.compile(
    r"(?P<count>\d{2,5})\s+(instances|samples|records|subjects|patients|cases)",
    re.IGNORECASE,
)
FEATURE_COUNT_PATTERN = re.compile(
    r"(?P<count>\d{1,3})\s+(features|attributes|variables)", re.IGNORECASE
)

# Pattern to match any line with a potential model name followed by multiple numbers
# More universal - matches "Word(s) number number number..."
# Handles models like "AdaBoostM1+LR", "Bagging+REPTree", "IBk/KNN", "JRip"
# Also handles ± notation like "0.973±0.018" or "0.960 ± 0.016" (with spaces) and % signs like "99.20%"
TEXT_TABLE_ROW_PATTERN = re.compile(
    r'^\s*([A-Za-z][A-Za-z0-9\s\+\-/]+?)\s+((?:\d+\.?\d*%?(?:\s*±\s*\d+\.?\d*)?\s+){2,}\d+\.?\d*%?(?:\s*±\s*\d+\.?\d*)?)\s*$',
    re.MULTILINE
)


def _map_model_name(raw: str) -> Tuple[str, bool]:
    lowered = raw.lower().strip()
    
    # Normalize spaces around operators (e.g., "AdaBoostM1 + LR" -> "adaboostm1+lr")
    lowered_normalized = lowered.replace(' + ', '+').replace(' +', '+').replace('+ ', '+')
    lowered_normalized = lowered_normalized.replace(' / ', '/').replace(' /', '/').replace('/ ', '/')
    lowered_normalized = lowered_normalized.replace('  ', ' ')  # collapse multiple spaces
    
    # Sort aliases by length (longest first) to match more specific patterns first
    # E.g., "adaboostm1+lr" should match before "adaboost" or "lr"
    sorted_aliases = sorted(MODEL_ALIASES.items(), key=lambda x: len(x[0]), reverse=True)
    
    for alias, canonical in sorted_aliases:
        if alias in lowered_normalized:
            return canonical, True
    
    cleaned = normalize_whitespace(raw)
    return cleaned, False


def _map_metric_header(raw: str) -> Optional[str]:
    lowered = raw.lower().strip()
    if lowered in ("model", "classifier", "algorithm", "method"):
        return "model"
    for alias, canonical in METRIC_ALIASES.items():
        if alias in lowered:
            return canonical
    return None


def _extract_from_text_table(text: str, logger: Optional[logging.Logger] = None) -> List[Dict[str, Any]]:
    """
    Universal extraction from text-based tables.
    Works by:
    1. Finding header lines with metric names using existing METRIC_ALIASES
    2. Finding data lines with model names (using MODEL_ALIASES) + numbers
    3. Dynamically mapping numbers to metrics based on header order
    """
    models_data = []
    lines = text.split('\n')
    
    # Step 1: Find header line and detect metric order using existing aliases
    metric_order = []
    header_line_idx = -1
    
    for idx, line in enumerate(lines):
        # Check if line contains multiple metric keywords from our aliases
        detected_metrics = []
        lower_line = line.lower()
        
        # Skip lines that are too long or have run-together words (no proper spacing)
        # E.g., "of0.148,sensitivityof0.851,falloutof0.157..." is not a valid header
        if len(line) > 200 or (len(line) > 80 and line.count(' ') < 5):
            continue
        
        # Prefer lines that start with "Classifier", "Model", "Algorithm", or "Method"
        starts_with_model_keyword = any(line.strip().startswith(kw) for kw in ['Classifier', 'Model', 'Algorithm', 'Method'])
        
        # Check each metric alias to see if it appears in this line
        for alias, canonical in METRIC_ALIASES.items():
            if alias in lower_line and canonical not in detected_metrics:
                detected_metrics.append(canonical)
        
        # If we found 3+ metrics, this is likely a header
        # Strongly prefer if it starts with a model keyword
        if len(detected_metrics) >= 3 and (starts_with_model_keyword or len(detected_metrics) >= 5):
            # Parse header tokens to get column-to-metric mapping
            # This preserves ALL columns, including ones we don't recognize
            tokens = line.split()
            metric_order = []
            
            for token in tokens:
                # Try to match this token to a metric
                token_lower = token.lower()
                matched_canonical = None
                
                for alias, canonical in METRIC_ALIASES.items():
                    if alias in token_lower:
                        matched_canonical = canonical
                        break
                
                # Append the matched canonical, or None for unrecognized columns
                metric_order.append(matched_canonical)
            
            header_line_idx = idx
            
            if logger:
                logger.info(f"Detected header on line {idx+1} with {len(metric_order)} columns")
                logger.info(f"Column mapping: {metric_order}")
            break
    
    # Step 2: Extract data rows (lines with model names + numbers)
    # Start searching after header if found, otherwise search all lines
    search_start = header_line_idx + 1 if header_line_idx >= 0 else 0
    
    for idx in range(search_start, len(lines)):
        line = lines[idx]
        
        # Try to match the pattern
        match = TEXT_TABLE_ROW_PATTERN.search(line)
        if not match:
            continue
        
        potential_model = match.group(1).strip()
        numbers_str = match.group(2).strip()
        
        # Skip header lines that contain metric keywords
        # E.g., "Model Accuracy Precision Sensitivity" is a header, not a model
        lower_potential = potential_model.lower()
        header_keywords = ['accuracy', 'precision', 'recall', 'sensitivity', 'specificity', 'f1', 'auc', 'roc']
        if any(keyword in lower_potential for keyword in header_keywords):
            if logger:
                logger.debug(f"Skipping header line: {potential_model}")
            continue
        
        # Skip overly complex model names (likely combined methods or descriptions)
        # E.g., "Proposedmethod Chi-Squared+SMO" should be skipped
        # But allow models like "AdaBoostM1+LR" or "Bagging+REPTree"
        if len(potential_model) > 30 or potential_model.count(' ') > 4:
            continue
        
        # Clean up the model name - remove trailing punctuation and spaces
        potential_model = potential_model.strip().rstrip('.,;:')
        
        # Check if this potential model name matches any of our model aliases
        canonical_model, is_mapped = _map_model_name(potential_model)
        
        # Only proceed if we got a reasonable model match OR the line has model keywords
        lower_potential = potential_model.lower()
        has_model_keyword = any(alias in lower_potential for alias in MODEL_ALIASES.keys())
        
        if not (is_mapped or has_model_keyword):
            continue
        
        # Extract and parse numbers (handles ± notation with optional spaces and % signs)
        try:
            numbers = []
            # First, normalize spaces around ± to make splitting easier
            numbers_str_normalized = re.sub(r'\s*±\s*', '±', numbers_str)
            
            for n in numbers_str_normalized.split():
                n = n.strip()
                if not n:
                    continue
                # Handle ± notation - take the first value (mean)
                if '±' in n:
                    n = n.split('±')[0].strip()
                # Handle % signs - strip them
                n = n.rstrip('%')
                # Try to parse as float
                try:
                    numbers.append(float(n))
                except ValueError:
                    continue
        except Exception:
            continue
        
        # Skip if we don't have enough numbers
        if len(numbers) < 2:
            continue
        
        # Step 3: Map numbers to metrics
        metrics = {}
        
        if metric_order:
            # Use detected metric order from header
            # Note: metric_order[0] is typically the model/classifier column (None)
            # Our numbers list doesn't include the model name, so we need to offset by 1
            # if the first column in the header is not a metric
            offset = 1 if metric_order and metric_order[0] is None else 0
            
            for i, value in enumerate(numbers):
                header_idx = i + offset
                if header_idx >= len(metric_order):
                    break
                metric_name = metric_order[header_idx]
                if metric_name is None:
                    # Skip columns we don't recognize (e.g., MAE, Fallout)
                    continue
                normalized_value = normalize_to_percentage(value)
                if normalized_value is not None:
                    metrics[metric_name] = normalized_value
        
        # Fallback: No header found OR header-based mapping failed - try intelligent assignment
        if len(metrics) == 0:
            # Accuracy usually first and >50, precision/recall in [0,1] or [50,100], etc.
            for i, value in enumerate(numbers):
                normalized_value = normalize_to_percentage(value)
                if normalized_value is not None:
                    # Use position-based fallback with common metric ordering
                    common_order = ['accuracy', 'precision', 'recall', 'f1', 'specificity', 'auc']
                    if i < len(common_order):
                        metrics[common_order[i]] = normalized_value
                    else:
                        # Extra values - just use generic names
                        metrics[f'metric_{i}'] = normalized_value
        
        if metrics:
            # Only add if we have a reasonable model name (not too complex)
            # and we have at least 3 metrics extracted
            if len(metrics) >= 3:
                models_data.append({
                    'raw_name': potential_model,
                    'canonical_name': canonical_model,
                    'mapped': is_mapped,
                    'metrics': metrics
                })
                if logger:
                    logger.info(f"Text extraction: {canonical_model} -> {list(metrics.keys())}")
    
    return models_data


def _extract_from_table(
    table: List[List[Any]],
    page_index: int,
    logger: Optional[logging.Logger] = None,
) -> Optional[TableExtraction]:
    df = pd.DataFrame(table)
    df.replace("", None, inplace=True)
    df.dropna(axis=0, how="all", inplace=True)
    df.dropna(axis=1, how="all", inplace=True)
    if df.empty or df.shape[1] < 2 or df.shape[0] < 2:
        return None

    header_idx = 0
    for idx in range(df.shape[0]):
        row = " ".join([str(val).lower() for val in df.iloc[idx].tolist() if val])
        if any(token in row for token in ("model", "classifier", "algorithm", "method")):
            header_idx = idx
            break

    header_row = df.iloc[header_idx].astype(str).tolist()
    body = df.iloc[header_idx + 1 :].reset_index(drop=True)
    if body.empty:
        return None

    mapped_columns: Dict[int, str] = {}
    has_model_col = False
    for col_idx, header in enumerate(header_row):
        mapped = _map_metric_header(str(header))
        if mapped:
            mapped_columns[col_idx] = mapped
            if mapped == "model":
                has_model_col = True
    if not has_model_col:
        # consider first column as model if not mapped
        mapped_columns[0] = "model"
        has_model_col = True
    if not has_model_col:
        return None

    models_payload: List[Dict[str, Any]] = []
    for _, row in body.iterrows():
        row_data = row.tolist()
        model_name_raw = None
        metrics: Dict[str, Optional[float]] = {}
        for col_idx, mapped in mapped_columns.items():
            value = row_data[col_idx] if col_idx < len(row_data) else None
            if mapped == "model":
                model_name_raw = str(value).strip() if value is not None else None
                continue
            metric_value = normalize_to_percentage(value)
            if metric_value is not None:
                metrics[mapped] = metric_value
        if not model_name_raw:
            continue
        canonical_name, mapped_flag = _map_model_name(model_name_raw)
        models_payload.append(
            {
                "page": page_index + 1,
                "raw_name": model_name_raw,
                "canonical_name": canonical_name,
                "mapped": mapped_flag,
                "metrics": metrics,
            }
        )

    if not models_payload:
        return None

    if logger:
        logger.info(
            "Extracted table on page %s with %s model rows",
            page_index + 1,
            len(models_payload),
        )

    return TableExtraction(
        caption=None,
        dataframe_json=body.to_json(),
        mapped_columns=mapped_columns,
        models=models_payload,
    )


def _detect_feature_selection(text: str) -> Optional[str]:
    lowered = text.lower()
    for alias, canonical in FEATURE_SELECTION_ALIASES.items():
        if alias in lowered:
            return canonical
    return None


def _detect_title(first_page_text: str) -> Optional[str]:
    lines = [line.strip() for line in first_page_text.splitlines() if line.strip()]
    if not lines:
        return None
    candidates = []
    for line in lines[:6]:
        if TITLE_PATTERN.match(line):
            candidates.append(line)
    if candidates:
        return candidates[0]
    return lines[0]


def extract_blueprint(pdf_path: Path, logger: Optional[logging.Logger] = None) -> Dict[str, Any]:
    """
    Extract structured blueprint data from a research paper PDF.
    """
    pdf_path = Path(pdf_path)
    if logger:
        logger.info("Starting extraction from PDF: %s", pdf_path)
    if not pdf_path.exists():
        raise FileNotFoundError(f"PDF not found: {pdf_path}")

    detected_datasets: Counter[str] = Counter()
    detected_models: Counter[str] = Counter()
    detected_metrics: Counter[str] = Counter()
    detected_protocols: Counter[str] = Counter()
    sample_sizes: Dict[str, int] = {}
    feature_counts: Dict[str, int] = {}

    table_extractions: List[TableExtraction] = []
    text_segments: List[str] = []

    paper_results: Dict[str, Dict[str, float]] = defaultdict(dict)
    model_mapping_hits: Dict[str, bool] = {}

    first_page_text: Optional[str] = None
    feature_selection_method: Optional[str] = None
    failed_pages: List[int] = []

    with pdfplumber.open(str(pdf_path)) as pdf:
        for page_index, page in enumerate(pdf.pages):
            # Robust text extraction with error handling for malformed PDFs
            text = ""
            page_failed = False
            try:
                text = page.extract_text() or ""
            except (TypeError, AttributeError, KeyError, ValueError) as e:
                if logger:
                    logger.warning(
                        "Failed to extract text from page %s: %s. Skipping text extraction.",
                        page_index + 1,
                        str(e),
                    )
                page_failed = True
                # Continue to try table extraction even if text extraction fails
            
            if text:
                text_segments.append(text)
                if page_index == 0:
                    first_page_text = text
                lowered = text.lower()
                for alias, canonical in DATASET_ALIASES.items():
                    if alias in lowered:
                        detected_datasets[canonical] += 1
                for alias, canonical in MODEL_ALIASES.items():
                    if alias in lowered:
                        detected_models[canonical] += 1
                for alias, canonical in METRIC_ALIASES.items():
                    if alias in lowered:
                        detected_metrics[canonical] += 1
                for split_key, pattern in SPLIT_PATTERNS.items():
                    if pattern.search(text):
                        detected_protocols[split_key] += 1
                if not feature_selection_method:
                    feature_selection_method = _detect_feature_selection(text)

                sample_match = SAMPLE_SIZE_PATTERN.search(text)
                if sample_match:
                    sample_sizes["primary"] = int(sample_match.group("count"))
                feature_match = FEATURE_COUNT_PATTERN.search(text)
                if feature_match:
                    feature_counts["primary"] = int(feature_match.group("count"))
                
                # Try text-based table extraction as fallback
                text_table_models = _extract_from_text_table(text, logger)
                if text_table_models:
                    if logger:
                        logger.info(f"Extracted {len(text_table_models)} models from text on page {page_index + 1}")
                    for model_payload in text_table_models:
                        canonical_model = model_payload["canonical_name"]
                        model_mapping_hits[canonical_model] = model_payload["mapped"]
                        detected_models[canonical_model] += 1
                        # Only update paper_results if this model doesn't have metrics yet (prefer first occurrence)
                        # Check if there are any actual metric values, not just an empty dict
                        has_existing_metrics = canonical_model in paper_results and len(paper_results[canonical_model]) > 0
                        if not has_existing_metrics:
                            for metric_name, metric_value in model_payload["metrics"].items():
                                detected_metrics[metric_name] += 1
                                paper_results[canonical_model][metric_name] = metric_value
                            if logger:
                                logger.info(f"Stored {canonical_model} results from page {page_index + 1} (first occurrence)")

            # Robust table extraction with error handling
            tables = []
            try:
                tables = page.extract_tables() or []
            except (TypeError, AttributeError, KeyError, ValueError) as e:
                if logger:
                    logger.warning(
                        "Failed to extract tables from page %s: %s. Skipping table extraction.",
                        page_index + 1,
                        str(e),
                    )
                page_failed = True
            
            if page_failed:
                failed_pages.append(page_index + 1)
            
            for table in tables:
                parsed = _extract_from_table(table, page_index, logger)
                if not parsed:
                    continue
                table_extractions.append(parsed)
                for model_payload in parsed.models:
                    canonical_model = model_payload["canonical_name"]
                    model_mapping_hits[canonical_model] = model_payload["mapped"]
                    detected_models[canonical_model] += 1
                    for metric_name, metric_value in model_payload["metrics"].items():
                        if metric_name == "model":
                            continue
                        detected_metrics[metric_name] += 1
                        paper_results[canonical_model][metric_name] = metric_value

    # ADAPTIVE SEMANTIC EXTRACTION: Use NLP to find models from full text
    # This enhances detection for papers with non-standard formats
    full_text = '\n'.join(text_segments)
    if full_text:
        if logger:
            logger.info("Running adaptive semantic extraction...")
        try:
            adaptive_models, adaptive_matches = extract_models_adaptive(full_text, logger)
            if logger:
                logger.info(f"Adaptive extraction returned {len(adaptive_models)} models: {adaptive_models}")
            # Add adaptively detected models to the detected list
            for model_name in adaptive_models:
                if model_name not in detected_models:
                    detected_models[model_name] += 1
                    if logger:
                        logger.info(f"Adaptive extraction found NEW model: {model_name}")
                else:
                    if logger:
                        logger.info(f"Adaptive extraction confirmed existing model: {model_name}")
                # ALWAYS mark adaptive models as mapped (even if already detected by rule-based)
                model_mapping_hits[model_name] = True
                if logger:
                    logger.info(f"  → Set model_mapping_hits['{model_name}'] = True")
        except Exception as e:
            if logger:
                logger.warning(f"Adaptive extraction failed: {e}. Falling back to rule-based.")
                import traceback
                logger.warning(traceback.format_exc())
    
    # BLACKLIST FILTERING: Handle models that are actually dataset/disease names
    # When we detect a blacklisted name (e.g., "Diabetes") with benchmarks,
    # and we have exactly 1 mapped model, remap the blacklisted name to the real model
    models_to_remap = {}
    models_to_remove = []
    
    # Get list of mapped models (from adaptive extraction)
    mapped_models = [m for m, hit in model_mapping_hits.items() if hit]
    
    for model_name in list(detected_models.keys()):
        if model_name.lower() in MODEL_NAME_BLACKLIST:
            # Check if this blacklisted name has benchmarks
            has_benchmarks = model_name in paper_results and len(paper_results[model_name]) > 0
            
            if has_benchmarks and len(mapped_models) == 1:
                # Remap: This is likely the results for the one real model
                real_model = mapped_models[0]
                models_to_remap[model_name] = real_model
                if logger:
                    logger.info(f"Remapping blacklisted '{model_name}' to '{real_model}' (paper benchmarks)")
            else:
                # No benchmarks or ambiguous - just remove it
                models_to_remove.append(model_name)
                if logger:
                    logger.info(f"Filtered out blacklisted model: '{model_name}'")
    
    # Apply remapping
    for old_name, new_name in models_to_remap.items():
        if old_name in paper_results:
            # Move benchmarks from old name to new name
            if new_name not in paper_results or len(paper_results[new_name]) == 0:
                paper_results[new_name] = paper_results[old_name]
            del paper_results[old_name]
        if old_name in detected_models:
            del detected_models[old_name]
    
    # Remove models without benchmarks
    for model_name in models_to_remove:
        del detected_models[model_name]
        if model_name in paper_results:
            del paper_results[model_name]
        if model_name in model_mapping_hits:
            del model_mapping_hits[model_name]
    
    primary_dataset = detected_datasets.most_common(1)[0][0] if detected_datasets else None

    detected_protocol_list = [key for key, _ in detected_protocols.most_common()]
    if not detected_protocol_list:
        detected_protocol_list = ["kfold10"]  # default assumption

    if not feature_selection_method:
        feature_selection_method = "none"
    
    # Extract hyperparameters from full text
    extracted_hyperparameters = {}
    if full_text:
        try:
            extracted_hyperparameters = extract_hyperparameters(full_text)
            if logger and extracted_hyperparameters:
                logger.info(f"Extracted hyperparameters: {extracted_hyperparameters}")
        except Exception as e:
            if logger:
                logger.warning(f"Hyperparameter extraction failed: {e}")
    
    # Detect preprocessing strategies from full text
    detected_preprocessing = {}
    if full_text:
        try:
            detected_preprocessing = detect_preprocessing(full_text)
            if logger and detected_preprocessing:
                logger.info(f"Detected preprocessing: {detected_preprocessing}")
        except Exception as e:
            if logger:
                logger.warning(f"Preprocessing detection failed: {e}")

    blueprint: Dict[str, Any] = {
        "paper": {
            "title": _detect_title(first_page_text or "") if first_page_text else None,
            "venue_year": None,
            "pdf_path": str(pdf_path),
            "slug": slugify(_detect_title(first_page_text or "") or pdf_path.stem),
        },
        "extraction": {
            "parsed_tables": len(table_extractions),
            "parsed_text_segments": len(text_segments),
            "table_extractions": [
                {
                    "page": te.models[0]["page"] if te.models else None,
                    "mapped_columns": te.mapped_columns,
                    "models": te.models,
                }
                for te in table_extractions
            ],
        },
        "dataset": {
            "primary": primary_dataset,
            "variant": None,
            "missing_policy": None,
            "sample_size": sample_sizes.get("primary"),
            "feature_count": feature_counts.get("primary"),
            "class_mapping": {},
        },
        "protocol": {
            "detected": detected_protocol_list,
            "ambiguous": [],
        },
        "models": {
            "detected": list(detected_models.keys()),
            "mapped": [
                model for model, hit in model_mapping_hits.items() if hit
            ],
            "feature_selection": feature_selection_method,
        },
        "metrics": {
            "detected": list({metric for metric in detected_metrics}),
            "canonical_order": CANONICAL_METRICS,
        },
        "hyperparameters": extracted_hyperparameters,
        "preprocessing": detected_preprocessing,
        "paper_results": paper_results,
        "warnings": [],
        "assumptions": [],
    }
    
    # Compute extraction confidence scores
    try:
        confidence_scores = compute_extraction_confidence(blueprint)
        blueprint["confidence"] = confidence_scores
        if logger:
            logger.info(f"Extraction confidence: {confidence_scores.get('overall', 0):.1%}")
    except Exception as e:
        if logger:
            logger.warning(f"Confidence scoring failed: {e}")
        blueprint["confidence"] = {}

    if not primary_dataset:
        blueprint["warnings"].append("Dataset could not be resolved – defaulting to auto.")

    if feature_selection_method == "approximate_metaheuristic":
        blueprint["assumptions"].append(
            "Metaheuristic feature selection approximated with chi-square/mutual information."
        )

    if not paper_results:
        blueprint["warnings"].append("No numeric benchmark table parsed from PDF.")
    
    if failed_pages:
        blueprint["warnings"].append(
            f"PDF extraction failed for {len(failed_pages)} page(s): {failed_pages}. "
            "This may be due to malformed PDF encoding or rasterized content."
        )

    if logger:
        logger.info(
            "Extraction complete. Tables: %s, Text segments: %s, Models detected: %s, Paper values: %s",
            blueprint["extraction"]["parsed_tables"],
            blueprint["extraction"]["parsed_text_segments"],
            len(detected_models),
            len(paper_results),
        )

    return blueprint

