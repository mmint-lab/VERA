"""
Dataset resolution helpers with UCI-first precedence.
"""

from __future__ import annotations

import io
import logging
from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple

import numpy as np
import pandas as pd
import requests
from sklearn import datasets as sk_datasets
from sklearn.datasets import fetch_openml

@dataclass
class DatasetBundle:
    name: str
    branch: str
    X: pd.DataFrame
    y: pd.Series
    feature_names: list
    target_name: str
    metadata: Dict[str, Any]


def _load_cleveland_uci(logger: Optional[logging.Logger] = None) -> DatasetBundle:
    url = "https://archive.ics.uci.edu/ml/machine-learning-databases/heart-disease/processed.cleveland.data"
    columns = [
        "age",
        "sex",
        "cp",
        "trestbps",
        "chol",
        "fbs",
        "restecg",
        "thalach",
        "exang",
        "oldpeak",
        "slope",
        "ca",
        "thal",
        "num",
    ]
    if logger:
        logger.info("Downloading Cleveland dataset from UCI repository.")
    response = requests.get(url, timeout=30)
    response.raise_for_status()

    data = pd.read_csv(io.StringIO(response.text), names=columns)
    data.replace("?", np.nan, inplace=True)
    data = data.apply(pd.to_numeric, errors="ignore")
    # Default policy: drop rows where ca or thal is NaN
    cleaned = data.dropna(subset=["ca", "thal"]).reset_index(drop=True)
    y = (cleaned["num"] > 0).astype(int)
    X = cleaned.drop(columns=["num"])
    metadata = {
        "rows_original": len(data),
        "rows_after_policy": len(cleaned),
        "missing_policy": "drop rows with nulls in ca/thal",
        "target_positive": "1 -> heart disease present",
        "target_negative": "0 -> no disease",
    }
    return DatasetBundle(
        name="Cleveland Heart Disease (UCI)",
        branch="uci",
        X=X,
        y=y,
        feature_names=list(X.columns),
        target_name="num",
        metadata=metadata,
    )


def _load_wisconsin_diagnostic(logger: Optional[logging.Logger] = None) -> DatasetBundle:
    if logger:
        logger.info("Loading Wisconsin Breast Cancer Diagnostic dataset via scikit-learn proxy.")
    dataset = sk_datasets.load_breast_cancer(as_frame=True)
    X = dataset.data
    y = pd.Series(dataset.target, name="target")
    metadata = {
        "rows_original": len(X),
        "rows_after_policy": len(X),
        "missing_policy": "scikit-learn proxy (no missing values)",
        "target_positive": f"{dataset.target_names[0]} mapped to 0, {dataset.target_names[1]} mapped to 1",
    }
    # sklearn uses malignant=0, benign=1; remap to malignant=1
    target_mapping = {0: 1, 1: 0}
    y = y.map(target_mapping)
    metadata["target_positive"] = "malignant=1, benign=0 (remapped from sklearn proxy)"
    return DatasetBundle(
        name="Wisconsin Breast Cancer (Diagnostic, UCI)",
        branch="uci",
        X=X,
        y=y,
        feature_names=list(X.columns),
        target_name="diagnosis",
        metadata=metadata,
    )


def _load_pima(logger: Optional[logging.Logger] = None) -> DatasetBundle:
    if logger:
        logger.info("Fetching Pima Indians Diabetes dataset via OpenML.")
    dataset = fetch_openml("diabetes", version=1, as_frame=True, parser="auto")
    X = dataset.data
    
    # Handle both string and numeric target formats
    y = dataset.target
    if y.dtype == object or str(y.dtype) == 'category':
        # Map string labels to binary integers
        # Handle various formats: 'tested_negative'/'tested_positive', 'negative'/'positive', 0/1 as strings
        y_str = y.astype(str).str.lower()
        
        # Create binary mapping
        y_binary = y_str.map({
            'tested_negative': 0,
            'tested_positive': 1,
            'negative': 0,
            'positive': 1,
            '0': 0,
            '1': 1,
        })
        
        # If mapping failed (NaN values), try to convert as-is
        if y_binary.isna().any():
            try:
                y = pd.to_numeric(y, errors='coerce').fillna(0).astype(int)
            except:
                # Last resort: binary encode based on unique values
                unique_vals = y.unique()
                if len(unique_vals) == 2:
                    y = (y == unique_vals[1]).astype(int)
                else:
                    raise ValueError(f"Cannot map Pima target values: {unique_vals}")
        else:
            y = y_binary.astype(int)
    else:
        y = y.astype(int)
    
    metadata = {
        "rows_original": len(X),
        "rows_after_policy": len(X),
        "missing_policy": "no explicit policy (dataset has no missing values)",
        "target_positive": "1 -> tested positive for diabetes",
        "target_negative": "0 -> tested negative",
    }
    return DatasetBundle(
        name="Pima Indians Diabetes (UCI)",
        branch="uci",
        X=X,
        y=y,
        feature_names=list(X.columns),
        target_name="class",
        metadata=metadata,
    )


def _load_statlog_heart(logger: Optional[logging.Logger] = None) -> DatasetBundle:
    if logger:
        logger.info("Fetching Statlog Heart dataset via OpenML (ID: 53).")
    dataset = fetch_openml("heart-statlog", version=1, as_frame=True, parser="auto")
    X = dataset.data
    y = dataset.target.astype(int) - 1  # convert to 0/1
    metadata = {
        "rows_original": len(X),
        "rows_after_policy": len(X),
        "missing_policy": "no missing values reported (OpenML)",
        "target_positive": "1 -> heart disease",
        "target_negative": "0 -> no heart disease",
    }
    return DatasetBundle(
        name="Statlog Heart (UCI)",
        branch="uci",
        X=X,
        y=y,
        feature_names=list(X.columns),
        target_name="class",
        metadata=metadata,
    )


def _load_iris(logger: Optional[logging.Logger] = None) -> DatasetBundle:
    dataset = sk_datasets.load_iris(as_frame=True)
    X = dataset.data
    y = pd.Series((dataset.target == 0).astype(int), name="is_setosa")
    metadata = {
        "rows_original": len(X),
        "rows_after_policy": len(X),
        "missing_policy": "no missing values (canonical dataset)",
        "target_positive": "1 -> setosa",
        "target_negative": "0 -> other species",
    }
    return DatasetBundle(
        name="Iris (UCI)",
        branch="uci",
        X=X,
        y=y,
        feature_names=list(X.columns),
        target_name="species",
        metadata=metadata,
    )


def _load_wine(logger: Optional[logging.Logger] = None) -> DatasetBundle:
    dataset = sk_datasets.load_wine(as_frame=True)
    X = dataset.data
    y = pd.Series((dataset.target == 0).astype(int), name="is_class_0")
    metadata = {
        "rows_original": len(X),
        "rows_after_policy": len(X),
        "missing_policy": "no missing values (canonical dataset)",
        "target_positive": "1 -> class 0",
        "target_negative": "0 -> other classes",
    }
    return DatasetBundle(
        name="Wine (UCI)",
        branch="uci",
        X=X,
        y=y,
        feature_names=list(X.columns),
        target_name="class",
        metadata=metadata,
    )


def _load_parkinsons(logger: Optional[logging.Logger] = None) -> DatasetBundle:
    if logger:
        logger.info("Downloading Parkinsons dataset from UCI repository.")
    url = "https://archive.ics.uci.edu/ml/machine-learning-databases/parkinsons/parkinsons.data"
    response = requests.get(url, timeout=30)
    response.raise_for_status()
    data = pd.read_csv(io.StringIO(response.text))
    X = data.drop(columns=["status", "name"])
    y = data["status"].astype(int)
    metadata = {
        "rows_original": len(X),
        "rows_after_policy": len(X),
        "missing_policy": "drop non-numeric 'name' column; dataset has no missing values",
        "target_positive": "1 -> Parkinson's disease",
        "target_negative": "0 -> control",
    }
    return DatasetBundle(
        name="Parkinsons (UCI)",
        branch="uci",
        X=X,
        y=y,
        feature_names=list(X.columns),
        target_name="status",
        metadata=metadata,
    )


def resolve_dataset(
    blueprint: Dict[str, Any],
    prefer: str = "uci",
    logger: Optional[logging.Logger] = None,
) -> Tuple[DatasetBundle, Dict[str, Any]]:
    """
    Resolve the dataset described in the blueprint using UCI-first precedence.
    Returns a DatasetBundle and metadata describing the resolution process.
    """
    detected = blueprint.get("dataset", {}).get("primary")
    metadata: Dict[str, Any] = {
        "requested": detected,
        "prefer": prefer,
        "warnings": [],
    }

    if detected:
        lowered = detected.lower()
    else:
        lowered = ""

    loader = None

    if "cleveland" in lowered or lowered.startswith("cleveland heart"):
        loader = _load_cleveland_uci
    elif "statlog" in lowered:
        loader = _load_statlog_heart
    elif "wisconsin" in lowered or "breast cancer" in lowered:
        loader = _load_wisconsin_diagnostic
    elif "pima" in lowered:
        loader = _load_pima
    elif "iris" in lowered:
        loader = _load_iris
    elif "wine" in lowered:
        loader = _load_wine
    elif "parkinson" in lowered:
        loader = _load_parkinsons

    if loader is None:
        metadata["warnings"].append(
            "Dataset not recognized; defaulting to Wisconsin Breast Cancer Diagnostic."
        )
        loader = _load_wisconsin_diagnostic

    bundle = loader(logger=logger)
    metadata["resolved"] = bundle.name
    metadata["branch"] = bundle.branch
    metadata["rows"] = len(bundle.X)
    metadata["features"] = len(bundle.X.columns)

    # Update blueprint with resolved details
    blueprint.setdefault("dataset", {})
    blueprint["dataset"]["primary"] = bundle.name
    blueprint["dataset"]["sample_size"] = metadata["rows"]
    blueprint["dataset"]["feature_count"] = metadata["features"]
    blueprint["dataset"]["resolved_branch"] = bundle.branch
    blueprint["dataset"]["missing_policy"] = bundle.metadata.get("missing_policy")
    blueprint["dataset"]["class_mapping"] = {
        "positive": bundle.metadata.get("target_positive"),
        "negative": bundle.metadata.get("target_negative"),
    }

    return bundle, metadata

