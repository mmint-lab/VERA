"""
Training and evaluation protocols for the replication bot.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, Iterable, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (
    AdaBoostClassifier,
    BaggingClassifier,
    ExtraTreesClassifier,
    GradientBoostingClassifier,
    RandomForestClassifier,
    StackingClassifier,
    VotingClassifier,
)
from sklearn.feature_selection import (
    RFE,
    SelectFromModel,
    SelectKBest,
    chi2,
    mutual_info_classif,
)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder, StandardScaler, RobustScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.naive_bayes import GaussianNB

from .dataset import DatasetBundle
from .utils import safe_mean_std
from .config import DEFAULT_MODEL_PARAMS

# Try to import native boosting libraries with graceful fallback
_NATIVE_XGBOOST_AVAILABLE = False
_NATIVE_LIGHTGBM_AVAILABLE = False
_NATIVE_CATBOOST_AVAILABLE = False

try:
    from xgboost import XGBClassifier
    _NATIVE_XGBOOST_AVAILABLE = True
except ImportError:
    XGBClassifier = None

try:
    from lightgbm import LGBMClassifier
    _NATIVE_LIGHTGBM_AVAILABLE = True
except ImportError:
    LGBMClassifier = None

try:
    from catboost import CatBoostClassifier
    _NATIVE_CATBOOST_AVAILABLE = True
except ImportError:
    CatBoostClassifier = None

# Log availability of native libraries
_logger = logging.getLogger(__name__)
if _NATIVE_XGBOOST_AVAILABLE:
    _logger.debug("Native XGBoost available")
if _NATIVE_LIGHTGBM_AVAILABLE:
    _logger.debug("Native LightGBM available")
if _NATIVE_CATBOOST_AVAILABLE:
    _logger.debug("Native CatBoost available")


def _create_model_registry():
    """
    Create the model registry dynamically based on available libraries.
    Uses native implementations when available, with sklearn fallbacks.
    """
    params = DEFAULT_MODEL_PARAMS
    
    registry = {
        # Core sklearn models
        "SVM": lambda seed, hp=None: SVC(
            probability=True,
            kernel=(hp or {}).get('kernel', params.svm_kernel),
            C=(hp or {}).get('svm_c', params.svm_c),
            gamma=(hp or {}).get('svm_gamma', params.svm_gamma),
            random_state=seed,
        ),
        "ANN": lambda seed, hp=None: MLPClassifier(
            hidden_layer_sizes=_parse_hidden_layers((hp or {}).get('hidden_layers', params.mlp_hidden_layers)),
            max_iter=(hp or {}).get('max_iter', params.mlp_max_iter),
            random_state=seed,
        ),
        "Decision Tree": lambda seed, hp=None: DecisionTreeClassifier(
            max_depth=(hp or {}).get('max_depth'),
            min_samples_split=(hp or {}).get('min_samples_split', params.rf_min_samples_split),
            random_state=seed,
        ),
        "Random Forest": lambda seed, hp=None: RandomForestClassifier(
            n_estimators=(hp or {}).get('n_estimators', params.rf_n_estimators),
            max_depth=(hp or {}).get('max_depth', params.rf_max_depth),
            min_samples_split=(hp or {}).get('min_samples_split', params.rf_min_samples_split),
            random_state=seed,
        ),
        "KNN": lambda seed, hp=None: KNeighborsClassifier(
            n_neighbors=(hp or {}).get('k_neighbors', params.knn_n_neighbors),
        ),
        "Logistic Regression": lambda seed, hp=None: LogisticRegression(
            max_iter=(hp or {}).get('max_iter', params.lr_max_iter),
            solver=params.lr_solver,
            random_state=seed,
        ),
        "Naive Bayes": lambda seed, hp=None: GaussianNB(),
        "AdaBoost": lambda seed, hp=None: AdaBoostClassifier(
            n_estimators=(hp or {}).get('n_estimators', params.ada_n_estimators),
            learning_rate=(hp or {}).get('learning_rate', params.ada_learning_rate),
            random_state=seed,
        ),
        "AdaBoost+LR": lambda seed, hp=None: AdaBoostClassifier(
            estimator=LogisticRegression(max_iter=params.lr_max_iter, random_state=seed),
            n_estimators=(hp or {}).get('n_estimators', 50),
            learning_rate=(hp or {}).get('learning_rate', params.ada_learning_rate),
            random_state=seed,
        ),
        "AdaBoost+DS": lambda seed, hp=None: AdaBoostClassifier(
            estimator=DecisionTreeClassifier(max_depth=1, random_state=seed),  # Decision Stump
            n_estimators=(hp or {}).get('n_estimators', 50),
            learning_rate=(hp or {}).get('learning_rate', params.ada_learning_rate),
            random_state=seed,
        ),
        "Bagging": lambda seed, hp=None: BaggingClassifier(
            n_estimators=(hp or {}).get('n_estimators', params.bag_n_estimators),
            random_state=seed,
        ),
        "Bagging+LR": lambda seed, hp=None: BaggingClassifier(
            estimator=LogisticRegression(max_iter=params.lr_max_iter, random_state=seed),
            n_estimators=(hp or {}).get('n_estimators', 10),
            random_state=seed,
        ),
        "Bagging+REPTree": lambda seed, hp=None: BaggingClassifier(
            estimator=DecisionTreeClassifier(random_state=seed),
            n_estimators=(hp or {}).get('n_estimators', 10),
            random_state=seed,
        ),
        "JRip": lambda seed, hp=None: DecisionTreeClassifier(
            random_state=seed,
            max_depth=(hp or {}).get('max_depth', 5),
        ),
        "Voting": lambda seed, hp=None: VotingClassifier(
            estimators=[
                ('lr', LogisticRegression(max_iter=params.lr_max_iter, random_state=seed)),
                ('rf', RandomForestClassifier(n_estimators=100, random_state=seed)),
                ('svc', SVC(probability=True, random_state=seed)),
            ],
            voting='soft',
        ),
        "Stacking": lambda seed, hp=None: StackingClassifier(
            estimators=[
                ('lr', LogisticRegression(max_iter=params.lr_max_iter, random_state=seed)),
                ('rf', RandomForestClassifier(n_estimators=100, random_state=seed)),
                ('svc', SVC(probability=True, random_state=seed)),
            ],
            final_estimator=LogisticRegression(max_iter=params.lr_max_iter, random_state=seed),
        ),
        "Extra Trees": lambda seed, hp=None: ExtraTreesClassifier(
            n_estimators=(hp or {}).get('n_estimators', params.rf_n_estimators),
            random_state=seed,
        ),
        "Gradient Boosting": lambda seed, hp=None: GradientBoostingClassifier(
            n_estimators=(hp or {}).get('n_estimators', params.gb_n_estimators),
            learning_rate=(hp or {}).get('learning_rate', params.gb_learning_rate),
            max_depth=(hp or {}).get('max_depth', params.gb_max_depth),
            random_state=seed,
        ),
    }
    
    # Add XGBoost - native if available, else sklearn approximation
    if _NATIVE_XGBOOST_AVAILABLE and XGBClassifier is not None:
        registry["XGBoost"] = lambda seed, hp=None: XGBClassifier(
            n_estimators=(hp or {}).get('n_estimators', params.gb_n_estimators),
            learning_rate=(hp or {}).get('learning_rate', params.gb_learning_rate),
            max_depth=(hp or {}).get('max_depth', params.gb_max_depth),
            random_state=seed,
            use_label_encoder=False,
            eval_metric='logloss',
            verbosity=0,
        )
        _logger.info("XGBoost: Using native implementation")
    else:
        registry["XGBoost"] = lambda seed, hp=None: GradientBoostingClassifier(
            n_estimators=(hp or {}).get('n_estimators', params.gb_n_estimators),
            learning_rate=(hp or {}).get('learning_rate', params.gb_learning_rate),
            max_depth=(hp or {}).get('max_depth', params.gb_max_depth),
            random_state=seed,
        )
        _logger.debug("XGBoost: Using sklearn GradientBoosting approximation")
    
    # Add LightGBM - native if available, else sklearn approximation
    if _NATIVE_LIGHTGBM_AVAILABLE and LGBMClassifier is not None:
        registry["LightGBM"] = lambda seed, hp=None: LGBMClassifier(
            n_estimators=(hp or {}).get('n_estimators', params.gb_n_estimators),
            learning_rate=(hp or {}).get('learning_rate', params.gb_learning_rate),
            max_depth=(hp or {}).get('max_depth', -1),  # LightGBM uses -1 for no limit
            num_leaves=(hp or {}).get('num_leaves', 31),
            random_state=seed,
            verbose=-1,
            force_row_wise=True,
        )
        _logger.info("LightGBM: Using native implementation")
    else:
        registry["LightGBM"] = lambda seed, hp=None: GradientBoostingClassifier(
            n_estimators=(hp or {}).get('n_estimators', params.gb_n_estimators),
            learning_rate=(hp or {}).get('learning_rate', params.gb_learning_rate),
            max_depth=(hp or {}).get('max_depth', 5),
            random_state=seed,
        )
        _logger.debug("LightGBM: Using sklearn GradientBoosting approximation")
    
    # Add CatBoost - native if available, else sklearn approximation
    if _NATIVE_CATBOOST_AVAILABLE and CatBoostClassifier is not None:
        registry["CatBoost"] = lambda seed, hp=None: CatBoostClassifier(
            n_estimators=(hp or {}).get('n_estimators', params.gb_n_estimators),
            learning_rate=(hp or {}).get('learning_rate', params.gb_learning_rate),
            max_depth=(hp or {}).get('max_depth', 6),
            random_state=seed,
            verbose=0,
        )
        _logger.info("CatBoost: Using native implementation")
    else:
        registry["CatBoost"] = lambda seed, hp=None: GradientBoostingClassifier(
            n_estimators=(hp or {}).get('n_estimators', params.gb_n_estimators),
            learning_rate=(hp or {}).get('learning_rate', params.gb_learning_rate),
            max_depth=(hp or {}).get('max_depth', 6),
            random_state=seed,
        )
        _logger.debug("CatBoost: Using sklearn GradientBoosting approximation")
    
    return registry


def _parse_hidden_layers(value) -> tuple:
    """Parse hidden layer specification to tuple."""
    if isinstance(value, tuple):
        return value
    if isinstance(value, str):
        # Handle comma-separated or dash-separated values
        parts = [p.strip() for p in value.replace('-', ',').replace('x', ',').split(',')]
        return tuple(int(p) for p in parts if p.isdigit())
    if isinstance(value, int):
        return (value,)
    return (100,)  # default


# Initialize model registry
MODEL_REGISTRY = _create_model_registry()


def get_available_native_libraries() -> Dict[str, bool]:
    """Return which native boosting libraries are available."""
    return {
        "XGBoost": _NATIVE_XGBOOST_AVAILABLE,
        "LightGBM": _NATIVE_LIGHTGBM_AVAILABLE,
        "CatBoost": _NATIVE_CATBOOST_AVAILABLE,
    }


TREE_BASED_MODELS = {
    "Decision Tree",
    "Random Forest",
    "AdaBoost",
    "AdaBoost+LR",
    "AdaBoost+DS",
    "Bagging",
    "Bagging+LR",
    "Bagging+REPTree",
    "JRip",
}


def _build_feature_selector(method: str, n_features: int, seed: int) -> Optional[BaseEstimator]:
    method = method or "none"
    if method == "none":
        return None
    if method == "chi2":
        k = min(10, n_features)
        return SelectKBest(score_func=chi2, k=k)
    if method in ("mi", "mutual_information"):
        k = min(10, n_features)
        return SelectKBest(score_func=mutual_info_classif, k=k)
    if method == "rfe":
        base = LogisticRegression(max_iter=1000, solver="lbfgs", random_state=seed)
        k = min(10, n_features)
        return RFE(estimator=base, n_features_to_select=k)
    if method == "l1":
        base = LogisticRegression(
            penalty="l1",
            solver="saga",
            max_iter=1000,
            random_state=seed,
        )
        return SelectFromModel(estimator=base, threshold="median")
    if method == "approximate_metaheuristic":
        k = min(10, n_features)
        return SelectKBest(score_func=mutual_info_classif, k=k)
    return None


def _build_preprocessor(
    X: pd.DataFrame,
    model_name: str,
    feature_selector: Optional[BaseEstimator],
    preprocessing_config: Optional[Dict[str, str]] = None,
) -> ColumnTransformer:
    """
    Build preprocessing pipeline based on detected paper strategies.
    
    Args:
        X: Input features
        model_name: Name of the model (affects scaling choice)
        feature_selector: Optional feature selection step
        preprocessing_config: Dict with keys 'imputation', 'scaling', 'encoding', 'outliers'
    """
    numeric_cols = X.select_dtypes(include=[np.number]).columns.tolist()
    categorical_cols = [col for col in X.columns if col not in numeric_cols]
    
    # Get preprocessing configuration (use defaults if not specified)
    config = preprocessing_config or {}
    imputation_strategy = config.get('imputation', 'median')
    scaling_strategy = config.get('scaling', 'standard')
    encoding_strategy = config.get('encoding', 'onehot')
    
    # Map imputation strategies to sklearn
    imputation_map = {
        'mean': 'mean',
        'median': 'median',
        'mode': 'most_frequent',
        'most_frequent': 'most_frequent',
        'drop': 'median',  # Can't use drop in pipeline, fallback to median
        'knn': 'median',   # KNN imputer would need separate handling
    }
    imputer_strategy = imputation_map.get(imputation_strategy, 'median')

    numeric_steps: List[Tuple[str, BaseEstimator]] = [
        ("imputer", SimpleImputer(strategy=imputer_strategy)),
    ]
    
    # Determine scaler based on paper strategy and model type
    scaler = None
    if model_name not in TREE_BASED_MODELS:
        # Map scaling strategies to sklearn
        if scaling_strategy == 'standard':
            scaler = StandardScaler()
        elif scaling_strategy == 'minmax':
            scaler = MinMaxScaler()
        elif scaling_strategy == 'robust':
            scaler = RobustScaler()
        elif scaling_strategy == 'none':
            scaler = None
        else:
            scaler = StandardScaler()  # Default
    
    # Override: chi-square requires non-negative features
    if feature_selector and isinstance(feature_selector, SelectKBest) and feature_selector.score_func == chi2:
        scaler = MinMaxScaler()
    
    if scaler is not None:
        numeric_steps.append(("scaler", scaler))

    numeric_pipeline = Pipeline(numeric_steps)

    # Categorical pipeline
    categorical_steps = [
        ("imputer", SimpleImputer(strategy="most_frequent")),
    ]
    
    # Add encoding based on strategy
    if encoding_strategy == 'onehot':
        categorical_steps.append(("encoder", OneHotEncoder(handle_unknown="ignore")))
    elif encoding_strategy == 'label':
        # For label encoding, we'd need OrdinalEncoder
        from sklearn.preprocessing import OrdinalEncoder
        categorical_steps.append(("encoder", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)))
    else:
        categorical_steps.append(("encoder", OneHotEncoder(handle_unknown="ignore")))
    
    categorical_pipeline = Pipeline(categorical_steps)

    transformers = []
    if numeric_cols:
        transformers.append(("numeric", numeric_pipeline, numeric_cols))
    if categorical_cols:
        transformers.append(("categorical", categorical_pipeline, categorical_cols))

    return ColumnTransformer(transformers)


def _compute_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_proba: Optional[np.ndarray],
) -> Dict[str, float]:
    metrics: Dict[str, float] = {}
    metrics["accuracy"] = accuracy_score(y_true, y_pred) * 100.0
    metrics["precision"] = precision_score(y_true, y_pred, zero_division=0) * 100.0
    metrics["recall"] = recall_score(y_true, y_pred, zero_division=0) * 100.0
    metrics["f1"] = f1_score(y_true, y_pred, zero_division=0) * 100.0

    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    if cm.size == 4:
        tn, fp, fn, tp = cm.ravel()
        specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    else:
        specificity = 0.0
    metrics["specificity"] = specificity * 100.0

    if y_proba is not None and len(np.unique(y_true)) > 1:
        metrics["auc"] = roc_auc_score(y_true, y_proba) * 100.0
    else:
        metrics["auc"] = float("nan")

    return metrics


def _predict_proba_or_decision(estimator: BaseEstimator, X: pd.DataFrame) -> Optional[np.ndarray]:
    if hasattr(estimator, "predict_proba"):
        proba = estimator.predict_proba(X)
        if isinstance(proba, list):
            proba = np.array(proba)
        # Assumes binary classification.
        if proba.shape[1] == 2:
            return proba[:, 1]
        return None
    if hasattr(estimator, "decision_function"):
        decision = estimator.decision_function(X)
        # Map decision scores to pseudo-probabilities via logistic transform.
        return 1 / (1 + np.exp(-decision))
    return None


def _evaluate_model(
    model_name: str,
    model: BaseEstimator,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
) -> Dict[str, float]:
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    y_proba = _predict_proba_or_decision(model, X_test)
    return _compute_metrics(y_test.to_numpy(), y_pred, y_proba)


def _build_pipeline(
    model_name: str,
    estimator: BaseEstimator,
    preprocessor: ColumnTransformer,
    feature_selector: Optional[BaseEstimator],
) -> Pipeline:
    steps: List[Tuple[str, Any]] = [("preprocess", preprocessor)]
    if feature_selector:
        steps.append(("feature_selection", feature_selector))
    steps.append(("estimator", estimator))
    return Pipeline(steps)


def _resolve_models(requested: Iterable[str]) -> List[str]:
    normalized = []
    for item in requested:
        if item in MODEL_REGISTRY:
            normalized.append(item)
    return normalized


def run_protocols(
    bundle: DatasetBundle,
    protocol_requests: Iterable[str],
    model_request: Iterable[str],
    feature_selection: str,
    seed: int,
    logger: Optional[logging.Logger] = None,
    blueprint: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    Execute requested protocols and models on the provided dataset bundle.
    
    Args:
        bundle: Dataset bundle with X and y
        protocol_requests: List of protocols to run (e.g., ["kfold10"])
        model_request: List of models to run or ["auto"]
        feature_selection: Feature selection method
        seed: Random seed
        logger: Optional logger
        blueprint: Extracted paper blueprint with hyperparameters and preprocessing config
    """
    X = bundle.X
    y = bundle.y

    n_features = X.shape[1]
    feature_selector = _build_feature_selector(feature_selection, n_features, seed)
    
    # Extract hyperparameters and preprocessing config from blueprint
    hyperparameters = None
    preprocessing_config = None
    if blueprint:
        hyperparameters = blueprint.get('hyperparameters', {})
        preprocessing_config = blueprint.get('preprocessing', {})
        if logger and hyperparameters:
            logger.info(f"Using extracted hyperparameters: {hyperparameters}")
        if logger and preprocessing_config:
            logger.info(f"Using detected preprocessing: {preprocessing_config}")

    protocol_results: Dict[str, Any] = {}

    requested_models = list(model_request)
    # Handle "auto" mode: use only models that have paper benchmark values
    if "auto" in (m.lower() for m in requested_models if isinstance(m, str)):
        if blueprint and "paper_results" in blueprint:
            # Only run models that have paper benchmark values (for comparison)
            paper_models = list(blueprint["paper_results"].keys())
            if paper_models:
                requested_models = paper_models
                if logger:
                    logger.info(f"Auto mode: using {len(paper_models)} models with paper benchmarks")
            else:
                if logger:
                    logger.warning("Auto mode requested but no paper benchmarks found. Running no models.")
                requested_models = []
        elif blueprint and "models" in blueprint and "mapped" in blueprint["models"]:
            # Fallback to mapped models if no paper_results
            mapped_models = blueprint["models"]["mapped"]
            if mapped_models:
                requested_models = mapped_models
                if logger:
                    logger.info(f"Auto mode: using {len(mapped_models)} mapped models (no paper benchmarks)")
            else:
                if logger:
                    logger.warning("Auto mode requested but no mapped models found. Running no models.")
                requested_models = []
        else:
            if logger:
                logger.warning("Auto mode requested but no blueprint provided. Running no models.")
            requested_models = []
    elif not requested_models or "all" in (m.lower() for m in requested_models if isinstance(m, str)):
        requested_models = list(MODEL_REGISTRY.keys())
    requested_models = _resolve_models(requested_models)
    if logger:
        logger.info("Running models: %s", requested_models)
        # Log native library status
        libs = get_available_native_libraries()
        native_models = [m for m in requested_models if m in libs and libs.get(m)]
        if native_models:
            logger.info(f"Using native implementations for: {native_models}")

    for protocol in protocol_requests:
        protocol = protocol or "kfold10"
        protocol_key = protocol.lower()
        logger and logger.info("Starting protocol: %s", protocol_key)
        if protocol_key.startswith("kfold"):
            k = int(protocol_key.replace("kfold", "")) if protocol_key != "kfold" else 10
            k = max(2, k)
            cv = StratifiedKFold(n_splits=k, shuffle=True, random_state=seed)
            protocol_results[protocol_key] = _run_kfold(
                X,
                y,
                cv,
                requested_models,
                feature_selector,
                seed,
                logger,
                hyperparameters,
                preprocessing_config,
            )
        elif protocol_key.startswith("holdout"):
            ratio_part = protocol_key.replace("holdout", "")
            try:
                train_pct, test_pct = ratio_part.split("_")
                test_size = int(test_pct) / 100.0
            except Exception:
                test_size = 0.3
            protocol_results[protocol_key] = _run_holdout(
                X,
                y,
                test_size,
                requested_models,
                feature_selector,
                seed,
                logger,
                hyperparameters,
                preprocessing_config,
            )
        else:
            # default to 10-fold CV
            cv = StratifiedKFold(n_splits=10, shuffle=True, random_state=seed)
            protocol_results[protocol_key] = _run_kfold(
                X,
                y,
                cv,
                requested_models,
                feature_selector,
                seed,
                logger,
                hyperparameters,
                preprocessing_config,
            )

    return protocol_results


def _instantiate_model(
    model_name: str, 
    seed: int, 
    hyperparameters: Optional[Dict[str, Any]] = None
) -> BaseEstimator:
    """
    Instantiate a model by name with optional hyperparameters.
    
    Args:
        model_name: Name of the model from MODEL_REGISTRY
        seed: Random seed for reproducibility
        hyperparameters: Dict of hyperparameters extracted from paper
    """
    factory = MODEL_REGISTRY.get(model_name)
    if factory is None:
        raise ValueError(f"Unsupported model: {model_name}")
    
    # Pass hyperparameters to factory if it accepts them
    import inspect
    sig = inspect.signature(factory)
    if 'hp' in sig.parameters:
        return factory(seed, hp=hyperparameters)
    else:
        return factory(seed)


def _run_kfold(
    X: pd.DataFrame,
    y: pd.Series,
    cv: StratifiedKFold,
    models: List[str],
    feature_selector: Optional[BaseEstimator],
    seed: int,
    logger: Optional[logging.Logger],
    hyperparameters: Optional[Dict[str, Any]] = None,
    preprocessing_config: Optional[Dict[str, str]] = None,
) -> Dict[str, Any]:
    fold_results: Dict[str, Dict[str, List[Dict[str, float]]]] = {
        model: {"folds": []} for model in models
    }
    for fold_idx, (train_idx, test_idx) in enumerate(cv.split(X, y)):
        X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
        y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]
        logger and logger.info("Fold %s/%s", fold_idx + 1, cv.get_n_splits())
        for model_name in models:
            estimator = _instantiate_model(model_name, seed, hyperparameters)
            preprocessor = _build_preprocessor(X, model_name, feature_selector, preprocessing_config)
            pipeline = _build_pipeline(model_name, estimator, preprocessor, feature_selector)
            metrics = _evaluate_model(model_name, pipeline, X_train, y_train, X_test, y_test)
            fold_results[model_name]["folds"].append(metrics)

    summary: Dict[str, Any] = {}
    for model_name, payload in fold_results.items():
        fold_metrics = payload["folds"]
        aggregated: Dict[str, float] = {}
        stds: Dict[str, float] = {}
        for metric_name in fold_metrics[0].keys():
            metric_values = [
                fold_metric.get(metric_name)
                for fold_metric in fold_metrics
                if metric_name in fold_metric and not np.isnan(fold_metric[metric_name])
            ]
            mean, std = safe_mean_std(metric_values)
            aggregated[metric_name] = mean if mean is not None else float("nan")
            stds[metric_name] = std if std is not None else float("nan")
        summary[model_name] = {
            "metrics": aggregated,
            "std": stds,
            "fold_metrics": fold_metrics,
        }
    return summary


def _run_holdout(
    X: pd.DataFrame,
    y: pd.Series,
    test_size: float,
    models: List[str],
    feature_selector: Optional[BaseEstimator],
    seed: int,
    logger: Optional[logging.Logger],
    hyperparameters: Optional[Dict[str, Any]] = None,
    preprocessing_config: Optional[Dict[str, str]] = None,
) -> Dict[str, Any]:
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        stratify=y,
        random_state=seed,
    )
    summary: Dict[str, Any] = {}
    for model_name in models:
        estimator = _instantiate_model(model_name, seed, hyperparameters)
        preprocessor = _build_preprocessor(X, model_name, feature_selector, preprocessing_config)
        pipeline = _build_pipeline(model_name, estimator, preprocessor, feature_selector)
        metrics = _evaluate_model(model_name, pipeline, X_train, y_train, X_test, y_test)
        summary[model_name] = {
            "metrics": metrics,
            "std": {metric: float("nan") for metric in metrics},
            "fold_metrics": [metrics],
        }
        logger and logger.info(
            "Holdout metrics for %s: %s",
            model_name,
            {k: round(v, 2) for k, v in metrics.items()},
        )
    return summary

