"""
Utility helpers for the replication bot.
"""

from __future__ import annotations

import json
import logging
import os
import random
import re
import string
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import numpy as np

WHITESPACE_RE = re.compile(r"\s+")
PERCENT_RE = re.compile(r"(-?\d+(?:[.,]\d+)?)(\s*%?)")
NON_ALNUM_RE = re.compile(r"[^a-z0-9]+")

LOGGER_NAME = "vera"


def slugify(text: str, max_length: int = 80) -> str:
    """
    Convert a text string into a filesystem-friendly slug.
    """
    text = text.strip().lower()
    text = NON_ALNUM_RE.sub("-", text)
    text = text.strip("-")
    if not text:
        text = "paper"
    return text[:max_length]


def normalize_whitespace(text: str) -> str:
    return WHITESPACE_RE.sub(" ", text).strip()


def parse_numeric_token(token: str) -> Optional[float]:
    """
    Attempt to parse a numeric token from a string. Handles commas and percents.
    Also handles ± notation (e.g., "0.973±0.018" -> 0.973).
    Returns the numeric value in original scale (not normalized).
    """
    if token is None:
        return None
    token = token.strip()
    
    # Handle ± notation - take the first value (mean), ignore std dev
    if '±' in token:
        token = token.split('±')[0].strip()
    
    token = token.replace(",", ".")
    token = token.replace("%", "")
    try:
        return float(token)
    except ValueError:
        return None


def normalize_to_percentage(value: Any) -> Optional[float]:
    """
    Normalize numeric value to percentage points [0, 100].
    Accepts raw floats (0-1 or 0-100) or strings with % or decimal separators.
    Also handles ± notation (e.g., "0.973±0.018" -> 97.3).
    """
    if value is None:
        return None
    if isinstance(value, (int, float)):
        numeric = float(value)
    elif isinstance(value, str):
        # Handle ± notation - take the first value (mean), ignore std dev
        value_str = value
        if '±' in value_str:
            value_str = value_str.split('±')[0].strip()
        
        match = PERCENT_RE.search(value_str.replace(",", "."))
        if not match:
            return None
        numeric = float(match.group(1))
        if match.group(2) and "%" in match.group(2):
            return numeric
    else:
        return None
    if numeric <= 1.5:  # assume ratio, convert to percentage
        numeric *= 100.0
    return numeric


def configure_logging(log_path: Path) -> logging.Logger:
    """
    Configure module-wide logging to stream to stdout and log file.
    """
    logger = logging.getLogger(LOGGER_NAME)
    logger.setLevel(logging.INFO)
    logger.propagate = False

    formatter = logging.Formatter(
        fmt="%(asctime)s | %(levelname)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    # Clear existing handlers when reconfiguring.
    if logger.handlers:
        for handler in list(logger.handlers):
            logger.removeHandler(handler)

    stream_handler = logging.StreamHandler()
    stream_handler.setFormatter(formatter)
    logger.addHandler(stream_handler)

    file_handler = logging.FileHandler(log_path, mode="w", encoding="utf-8")
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)

    logger.info("Logging configured. Log file: %s", log_path)
    return logger


def set_global_seed(seed: int) -> None:
    """
    Ensure reproducibility by setting Python, NumPy seeds and disabling hash randomization.
    """
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)


def gather_environment_info() -> Dict[str, Any]:
    """
    Collect Python and library version information for provenance logging.
    """
    import platform
    import sys

    info: Dict[str, Any] = {
        "timestamp": datetime.utcnow().isoformat() + "Z",
        "python_version": sys.version,
        "platform": platform.platform(),
    }
    try:
        import pandas
        import sklearn
        import pdfplumber
        import numpy as np  # noqa: F811
        import matplotlib

        info.update(
            {
                "pandas_version": pandas.__version__,
                "sklearn_version": sklearn.__version__,
                "pdfplumber_version": pdfplumber.__version__,
                "numpy_version": np.__version__,
                "matplotlib_version": matplotlib.__version__,
            }
        )
    except Exception as exc:  # pragma: no cover - best-effort probe
        info["library_version_error"] = str(exc)
    return info


def save_json(data: Dict[str, Any], path: Path) -> None:
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")


def detect_best_candidate(text: str, candidates: Iterable[Tuple[str, str]]) -> Optional[str]:
    """
    Given raw text and iterable of (pattern, value) pairs, return the value for the first
    regex pattern that matches.
    """
    lowered = text.lower()
    for pattern, value in candidates:
        if re.search(pattern, lowered):
            return value
    return None


def tokenize_lower(text: str) -> List[str]:
    return [tok.strip(string.punctuation) for tok in text.lower().split()]


def ensure_directory(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


@dataclass
class TableExtraction:
    caption: Optional[str]
    dataframe_json: str
    mapped_columns: Dict[int, str]
    models: List[Dict[str, Any]]


def safe_mean_std(values: List[float]) -> Tuple[Optional[float], Optional[float]]:
    if not values:
        return None, None
    arr = np.array(values, dtype=float)
    return float(arr.mean()), float(arr.std(ddof=0)) if arr.size > 1 else 0.0

