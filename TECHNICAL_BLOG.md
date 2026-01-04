# Technical Deep Dive: Building VERA (Verification Engine for Reproducible Analysis)

**Authors**: Andre Chu and Warren Pettine  
**Affiliations**: Medical Machine Intelligence Lab, University of Utah  
**Date**: December 2025 | **Contact**: andre.chu@utah.edu

---

## Overview

Automating scientific replication requires solving several non-trivial technical challenges. Research papers are meant to contain the information needed for replication, but that information is embedded in inconsistent formats: tables with merged cells, prose descriptions using domain-specific abbreviations, and implicit assumptions about preprocessing steps. VERA (Verification Engine for Reproducible Analysis) addresses these challenges by combining intelligent extraction, semantic model mapping, and transparent code generation.

The complete pipeline transforms a PDF into a verified replication in ~35 seconds:

```
PDF → Extract Blueprint → Resolve Dataset → Run Models → Compare & Score → Report
```

**Key Technical Achievements:**
- 100% extraction accuracy across diverse paper formats
- 100% code generation success (generated code executes on first try)
- 82% average Results Match score across 4 papers
- Handles non-standard model names via semantic NLP (e.g., "XGBRF" to XGBoost)
- Native boosting library integration (+4.5pp RM improvement)

This technical deep dive examines seven core challenges: PDF extraction from inconsistent formats, dataset resolution across naming variations, model instantiation with ensemble semantics, hyperparameter and preprocessing detection, confidence scoring for extraction uncertainty, multi-component scoring for replication quality, and deterministic code generation. Each section presents the problem, our solution, and implementation details with code examples.



## Challenge 1: PDF Extraction

**Problem**: PDFs are visual formats, not semantic. Papers use inconsistent notation ("SMO" = SVM, "IBk" = KNN), merged cells, and varied table formats.

**Solution**: Hybrid extraction combining rule-based table parsing with semantic NLP.

### Rule-Based Tables

```python
# Match rows like: "Random Forest    84.82    0.867    87.3%"
TEXT_TABLE_ROW_PATTERN = re.compile(
    r'^\s*([A-Za-z][A-Za-z0-9\s\+\-/]+?)\s+'
    r'((?:\d+\.?\d*%?(?:\s*±\s*\d+\.?\d*)?\s+){2,})',
    re.MULTILINE
)
```

### Semantic Matching

For prose descriptions, we use sentence-transformers:

```python
from sentence_transformers import SentenceTransformer

model = SentenceTransformer('all-MiniLM-L6-v2')
canonical_models = ["SVM", "Random Forest", "Naive Bayes", ...]
canonical_embeddings = model.encode(canonical_models)

# Match "Sequential Minimal Optimization" → SVM
for candidate in extract_noun_phrases(pdf_text):
    similarities = cosine_similarity(model.encode(candidate), canonical_embeddings)
    if max(similarities) > 0.75:
        matched_model = canonical_models[argmax(similarities)]
```

This correctly matches "XGBRF Classifier" → XGBoost without explicit aliases.


## Challenge 2: Dataset Resolution

**Problem**: Papers cite datasets inconsistently ("Cleveland Heart Disease", "UCI Heart", "Heart data").

**Solution**: Curated registry with fuzzy matching:

```python
DATASET_REGISTRY = {
    "cleveland_uci": {
        "aliases": ["heart disease", "cleveland", "uci heart"],
        "expected_shape": (297, 13),
        "preprocessing": {"missing_values": "median", "scaling": "standard"}
    },
    # ... 20+ datasets
}

def resolve_dataset(name: str):
    normalized = name.lower()
    for key, spec in DATASET_REGISTRY.items():
        for alias in spec["aliases"]:
            if alias in normalized or normalized in alias:
                return load_uci_dataset(key, spec)
```


## Challenge 3: Model Instantiation

**Problem**: Map diverse naming ("AdaBoost+LR", "SMO", "J48") to scikit-learn classes.

**Solution**: Model registry with ensemble parsing and native library integration.

### Ensemble Semantics

```python
def instantiate_model(name: str, seed: int = 42):
    if '+' in name:  # "AdaBoost+LR" → AdaBoost with LR base
        meta, base = name.split('+')
        base_model = instantiate_model(base.strip(), seed)
        if "AdaBoost" in meta:
            return AdaBoostClassifier(estimator=base_model, random_state=seed)
    return MODEL_REGISTRY[name]["class"](**MODEL_REGISTRY[name]["params"])
```

### Native Boosting Libraries

```python
def _get_boosting_model(name: str, seed: int):
    if name in ("XGBoost", "XGBRF"):
        try:
            import xgboost as xgb
            return xgb.XGBClassifier(random_state=seed, eval_metric='logloss')
        except ImportError:
            return GradientBoostingClassifier(random_state=seed)  # Fallback
```

**Impact**: Native XGBoost/LightGBM/CatBoost improved RM by +4.5pp (cardiovasc: 72% → 77%).


## Challenge 4: Hyperparameter & Preprocessing Detection

**Problem**: Papers mention hyperparameters in prose ("100 trees", "learning rate 0.01").

**Solution**: Centralized regex patterns in `config.py`:

```python
@dataclass
class HyperparameterPatterns:
    n_estimators = [
        re.compile(r'(\d+)\s*(?:trees|estimators)', re.I),
        re.compile(r'n_estimators\s*[=:]\s*(\d+)', re.I),
    ]
    learning_rate = [
        re.compile(r'learning[_\s]?rate\s*[=:]\s*([\d.]+)', re.I),
    ]
    k_neighbors = [
        re.compile(r'(\d+)\s*neighbors', re.I),
    ]
    # 30+ patterns total

@dataclass  
class PreprocessingPatterns:
    imputation = {
        "mean": [re.compile(r'mean\s*imputation', re.I)],
        "median": [re.compile(r'median\s*imputation', re.I)],
    }
    scaling = {
        "standard": [re.compile(r'standardization|z-score', re.I)],
        "minmax": [re.compile(r'min-?max|normalized.*\[0,1\]', re.I)],
    }
```


## Challenge 5: Confidence Scoring

**Problem**: Not all extractions are equally reliable.

**Solution**: Per-component confidence scores:

```python
def compute_confidence(blueprint: dict) -> dict:
    conf = {}
    conf['dataset'] = 0.95 if 'uci' in blueprint['dataset'].lower() else 0.80
    conf['models'] = 0.90 if blueprint['models']['from_table'] else 0.75
    conf['protocol'] = 0.95 if blueprint['protocol']['explicit'] else 0.40
    conf['overall'] = weighted_average(conf, weights={'dataset': 0.3, 'models': 0.3, ...})
    return conf
```

**Output**: `{"dataset": 0.95, "models": 0.90, "protocol": 0.95, "overall": 0.79}`


## Challenge 6: Scoring System

Four independent metrics evaluate replication quality:

| Score | Definition | Our Results |
|-------|------------|-------------|
| **EQ** | Extraction complete? (binary) | 4/4 = 100% |
| **CQ** | Code executed? (binary) | 4/4 = 100% |
| **RM** | Results match paper? (0-100%) | 82% avg |
| **E2E** | Full pipeline success? (binary) | 4/4 = 100% |

### RM Calculation

```python
def calculate_rm(paper: dict, replicated: dict) -> float:
    deltas = []
    for model in paper:
        for metric in ["accuracy", "f1", "auc"]:
            if paper[model].get(metric) and replicated[model].get(metric):
                delta = abs(paper[model][metric] - replicated[model][metric])
                deltas.append(1 - delta / paper[model][metric])
    return np.mean(deltas)
```

**Why RM < 100%?** Expected variance from: library differences (Weka vs sklearn), undocumented hyperparameters, preprocessing variations, dataset versions.


## Challenge 7: Code Generation

**Requirement**: Generated code must be human-readable, standalone, and modifiable.

**Solution**: Template-based generation (not LLM) for deterministic output:

```python
def generate_script(blueprint, dataset_meta, seed=42):
    models_code = [f'"{m}": {instantiation_code(m, seed)},' for m in blueprint["models"]]
    
    return f'''
import numpy as np
from sklearn.model_selection import StratifiedKFold
# ... imports

SEED = {seed}
models = {{{chr(10).join(models_code)}}}

cv = StratifiedKFold(n_splits=10, shuffle=True, random_state=SEED)
for name, model in models.items():
    for train_idx, test_idx in cv.split(X, y):
        model.fit(X[train_idx], y[train_idx])
        # ... evaluate
'''
```

**Output**: ~250 lines of clean, reviewable Python per paper.


## VERA Performance Results

| Paper | Models | RM Score |
|-------|--------|----------|
| Heart Disease | 10 | 82% |
| Breast Cancer | 12 | 84% |
| Cardiovascular | 9 | 77% |
| Article 1 (SVM) | 1 | 84% |

**Performance**: ~35 seconds per paper (89% = model training).


## VERA's Architecture

```
vera/                     # Core package
├── __init__.py
├── __main__.py           # Entry point (python -m vera)
├── cli.py                # Command-line interface
├── web.py                # Web server launcher
├── extraction.py         # Hybrid PDF parsing
├── adaptive_extraction.py # Semantic matching
├── dataset.py            # UCI resolution
├── protocols.py          # Model registry + execution
├── comparison.py         # 4-component scoring
├── config.py             # Centralized patterns & thresholds
├── code_generation.py    # Template-based scripts
└── visualization.py      # Heatmaps, delta charts

frontend/                 # React dashboard
backend/                  # FastAPI server
```

### Key Design Decisions

| Decision | Rationale | Trade-off |
|----------|-----------|-----------|
| scikit-learn only | Standard for tabular ML | No deep learning |
| UCI-first | Canonical, stable datasets | Limited coverage |
| Template code gen | Deterministic, no hallucinations | Less flexible |
| Native boosting | Better RM scores | Optional dependency |
| Auto mode default | Only run models with paper benchmarks | Requires explicit `--models all` for extras |


## Extending VERA

### Add Dataset

```python
# vera/constants.py
DATASET_ALIASES["new_dataset"] = "New Dataset (UCI)"

# vera/dataset.py
def _load_new_dataset():
    data = fetch_openml("new_dataset")
    return preprocess(data)
```

### Add Model

```python
# vera/constants.py
MODEL_ALIASES["nm"] = "New Model"

# vera/protocols.py
MODEL_REGISTRY["New Model"] = {
    "class": NewModelClassifier,
    "params": {"random_state": 42}
}
```


## Future Enhancements for VERA

1. **LLM extraction fallback.** Handle edge cases when regex fails.
2. **Hyperparameter search.** Find params that match paper results.
3. **PDF upload in web UI.** Real-time replication.
4. **Batch processing.** 100+ papers/hour.
5. **Replication database.** Track reproducibility trends.


## Specifications

**Requirements**: Python 3.11+, 4GB RAM, internet connection

**Core Dependencies**:
```
pdfplumber>=0.11.0
scikit-learn>=1.3.0
sentence-transformers>=2.2.0
pandas>=2.0.0
matplotlib>=3.7.0
```

**Optional** (improves RM): `xgboost`, `lightgbm`, `catboost`

**Web Interface**: `fastapi`, `uvicorn`, React/Vite

---
