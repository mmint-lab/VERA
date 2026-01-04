"""
Centralized configuration for the Replication Agent.
All configurable parameters in one place - no hardcoding throughout the codebase.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Dict, List, Pattern, Optional
import logging

logger = logging.getLogger(__name__)


# =============================================================================
# SCORING WEIGHTS
# =============================================================================

@dataclass
class ScoreWeights:
    """Weights for computing EQ, CQ, RM scores."""
    
    # Extraction Quality weights
    eq_dataset: float = 0.35
    eq_models: float = 0.45
    eq_metrics: float = 0.20
    
    # Code Quality weights
    cq_executability: float = 0.40
    cq_model_mapping: float = 0.40
    cq_repro_seeds: float = 0.20
    
    # Results Match weights
    rm_mean_norm_ae: float = 0.50
    rm_band_rate: float = 0.30
    rm_rank_tau: float = 0.20
    
    # Tolerance for "within band" comparison (percentage points)
    rm_tolerance_pp: float = 5.0


DEFAULT_SCORE_WEIGHTS = ScoreWeights()


# =============================================================================
# HYPERPARAMETER EXTRACTION PATTERNS
# =============================================================================

@dataclass
class HyperparameterPatterns:
    """Regex patterns for extracting hyperparameters from paper text."""
    
    # Number of estimators/trees
    n_estimators: List[Pattern] = field(default_factory=lambda: [
        re.compile(r'(\d+)\s*(?:trees|estimators|iterations|base\s*learners)', re.IGNORECASE),
        re.compile(r'(?:n_estimators|num_trees|n_trees)\s*[=:]\s*(\d+)', re.IGNORECASE),
        re.compile(r'ensemble\s*(?:of|with)\s*(\d+)', re.IGNORECASE),
    ])
    
    # Max depth for trees
    max_depth: List[Pattern] = field(default_factory=lambda: [
        re.compile(r'(?:max[_\s]?depth|depth)\s*[=:]\s*(\d+)', re.IGNORECASE),
        re.compile(r'depth\s*(?:of|=)\s*(\d+)', re.IGNORECASE),
        re.compile(r'(\d+)\s*(?:level|deep)\s*tree', re.IGNORECASE),
    ])
    
    # Learning rate
    learning_rate: List[Pattern] = field(default_factory=lambda: [
        re.compile(r'learning[_\s]?rate\s*[=:]\s*([\d.]+)', re.IGNORECASE),
        re.compile(r'lr\s*[=:]\s*([\d.]+)', re.IGNORECASE),
        re.compile(r'step\s*size\s*[=:]\s*([\d.]+)', re.IGNORECASE),
        re.compile(r'eta\s*[=:]\s*([\d.]+)', re.IGNORECASE),
    ])
    
    # K neighbors
    k_neighbors: List[Pattern] = field(default_factory=lambda: [
        re.compile(r'k\s*[=:]\s*(\d+)', re.IGNORECASE),
        re.compile(r'(\d+)\s*(?:nearest\s*)?neighbors', re.IGNORECASE),
        re.compile(r'(\d+)-?nn', re.IGNORECASE),
    ])
    
    # C parameter for SVM
    svm_c: List[Pattern] = field(default_factory=lambda: [
        re.compile(r'(?:regularization|penalty)\s*(?:parameter)?\s*[Cc]\s*[=:]\s*([\d.]+)', re.IGNORECASE),
        re.compile(r'\bC\s*[=:]\s*([\d.]+)', re.IGNORECASE),
        re.compile(r'cost\s*[=:]\s*([\d.]+)', re.IGNORECASE),
    ])
    
    # Gamma for SVM/RBF kernel
    svm_gamma: List[Pattern] = field(default_factory=lambda: [
        re.compile(r'gamma\s*[=:]\s*([\d.]+|auto|scale)', re.IGNORECASE),
        re.compile(r'rbf\s*(?:kernel)?\s*(?:with)?\s*gamma\s*[=:]\s*([\d.]+)', re.IGNORECASE),
    ])
    
    # Kernel type
    kernel: List[Pattern] = field(default_factory=lambda: [
        re.compile(r'(linear|rbf|poly|polynomial|sigmoid)\s*kernel', re.IGNORECASE),
        re.compile(r'kernel\s*[=:]\s*(linear|rbf|poly|polynomial|sigmoid)', re.IGNORECASE),
    ])
    
    # Hidden layers for neural networks
    hidden_layers: List[Pattern] = field(default_factory=lambda: [
        re.compile(r'(\d+)\s*hidden\s*(?:layer|neuron|unit|node)s?', re.IGNORECASE),
        re.compile(r'hidden[_\s]?layer[_\s]?sizes?\s*[=:]\s*\(?(\d+(?:\s*,\s*\d+)*)\)?', re.IGNORECASE),
        re.compile(r'architecture\s*[=:]\s*(\d+(?:\s*[-x,]\s*\d+)+)', re.IGNORECASE),
    ])
    
    # Min samples for tree splits
    min_samples_split: List[Pattern] = field(default_factory=lambda: [
        re.compile(r'min[_\s]?samples[_\s]?split\s*[=:]\s*(\d+)', re.IGNORECASE),
        re.compile(r'minimum\s*samples?\s*(?:to|for)\s*split\s*[=:]\s*(\d+)', re.IGNORECASE),
    ])
    
    # Max features
    max_features: List[Pattern] = field(default_factory=lambda: [
        re.compile(r'max[_\s]?features\s*[=:]\s*([\d.]+|sqrt|log2|auto)', re.IGNORECASE),
        re.compile(r'(\d+)\s*features?\s*(?:per|at\s*each)\s*(?:tree|split|node)', re.IGNORECASE),
    ])


DEFAULT_HP_PATTERNS = HyperparameterPatterns()


# =============================================================================
# PREPROCESSING DETECTION PATTERNS
# =============================================================================

@dataclass
class PreprocessingPatterns:
    """Regex patterns for detecting preprocessing strategies in paper text."""
    
    # Imputation strategies
    imputation: Dict[str, List[Pattern]] = field(default_factory=lambda: {
        "mean": [
            re.compile(r'mean\s*(?:value)?\s*(?:imputation|replacement|filling|substitution)', re.IGNORECASE),
            re.compile(r'(?:impute|replace|fill)(?:d|ing)?\s*(?:with|by|using)?\s*(?:the)?\s*mean', re.IGNORECASE),
            re.compile(r'missing\s*values?\s*(?:were|was)?\s*(?:replaced|filled|imputed)\s*(?:with|by)?\s*(?:the)?\s*mean', re.IGNORECASE),
        ],
        "median": [
            re.compile(r'median\s*(?:value)?\s*(?:imputation|replacement|filling|substitution)', re.IGNORECASE),
            re.compile(r'(?:impute|replace|fill)(?:d|ing)?\s*(?:with|by|using)?\s*(?:the)?\s*median', re.IGNORECASE),
            re.compile(r'missing\s*values?\s*(?:were|was)?\s*(?:replaced|filled|imputed)\s*(?:with|by)?\s*(?:the)?\s*median', re.IGNORECASE),
        ],
        "mode": [
            re.compile(r'mode\s*(?:value)?\s*(?:imputation|replacement|filling)', re.IGNORECASE),
            re.compile(r'most\s*frequent\s*(?:value)?\s*(?:imputation|replacement)', re.IGNORECASE),
        ],
        "knn": [
            re.compile(r'k-?nn\s*(?:imputation|imputer)', re.IGNORECASE),
            re.compile(r'(?:impute|fill)\s*(?:using|with)\s*k-?nearest', re.IGNORECASE),
        ],
        "drop": [
            re.compile(r'(?:remove|delete|drop|discard)(?:d|ing)?\s*(?:rows?|samples?|instances?)\s*with\s*missing', re.IGNORECASE),
            re.compile(r'missing\s*values?\s*(?:were|was)?\s*(?:removed|deleted|dropped|discarded)', re.IGNORECASE),
        ],
    })
    
    # Scaling strategies
    scaling: Dict[str, List[Pattern]] = field(default_factory=lambda: {
        "standard": [
            re.compile(r'standard(?:ization|ized|ize|scaler)', re.IGNORECASE),
            re.compile(r'z-?score\s*(?:normalization|scaling|standardization)?', re.IGNORECASE),
            re.compile(r'(?:subtract|minus)\s*(?:the)?\s*mean\s*(?:and)?\s*(?:divide|scale)\s*(?:by)?\s*(?:the)?\s*(?:standard\s*)?deviation', re.IGNORECASE),
            re.compile(r'zero\s*mean\s*(?:and)?\s*unit\s*variance', re.IGNORECASE),
        ],
        "minmax": [
            re.compile(r'min[_\-\s]?max\s*(?:normalization|scaling|scaler)?', re.IGNORECASE),
            re.compile(r'normali[sz](?:ed|ation|e)\s*(?:to|into|between)?\s*\[?\s*0\s*[,\-]\s*1\s*\]?', re.IGNORECASE),
            re.compile(r'scal(?:ed|ing)\s*(?:to|into|between)?\s*\[?\s*0\s*[,\-]\s*1\s*\]?', re.IGNORECASE),
            re.compile(r'(?:range|interval)\s*\[?\s*0\s*[,\-]\s*1\s*\]?', re.IGNORECASE),
        ],
        "robust": [
            re.compile(r'robust\s*scal(?:er|ing)', re.IGNORECASE),
            re.compile(r'(?:median|iqr)\s*(?:based)?\s*scal(?:er|ing)', re.IGNORECASE),
        ],
        "none": [
            re.compile(r'no\s*(?:feature)?\s*(?:normalization|scaling|standardization)', re.IGNORECASE),
            re.compile(r'without\s*(?:any)?\s*(?:normalization|scaling|preprocessing)', re.IGNORECASE),
        ],
    })
    
    # Outlier handling
    outliers: Dict[str, List[Pattern]] = field(default_factory=lambda: {
        "iqr": [
            re.compile(r'iqr\s*(?:method|rule|based)?\s*(?:for)?\s*(?:outlier)?', re.IGNORECASE),
            re.compile(r'inter[_\-\s]?quartile\s*range', re.IGNORECASE),
            re.compile(r'(?:outliers?)\s*(?:detected|removed|identified)\s*(?:using|with|by)?\s*(?:the)?\s*iqr', re.IGNORECASE),
        ],
        "zscore": [
            re.compile(r'z-?score\s*(?:method)?\s*(?:for)?\s*(?:outlier)?', re.IGNORECASE),
            re.compile(r'(?:outliers?)\s*(?:with)?\s*\|?z\|?\s*[>≥]\s*([\d.]+)', re.IGNORECASE),
        ],
        "none": [
            re.compile(r'no\s*outlier\s*(?:removal|treatment|handling)', re.IGNORECASE),
            re.compile(r'outliers?\s*(?:were|was)?\s*(?:not|kept|retained)', re.IGNORECASE),
        ],
    })
    
    # Feature encoding
    encoding: Dict[str, List[Pattern]] = field(default_factory=lambda: {
        "onehot": [
            re.compile(r'one[_\-\s]?hot\s*(?:encoding|encoded|encoder)?', re.IGNORECASE),
            re.compile(r'dummy\s*(?:variable|encoding|coded)', re.IGNORECASE),
        ],
        "label": [
            re.compile(r'label\s*(?:encoding|encoded|encoder)', re.IGNORECASE),
            re.compile(r'(?:integer|ordinal)\s*encoding', re.IGNORECASE),
        ],
        "target": [
            re.compile(r'target\s*(?:encoding|encoded|encoder)', re.IGNORECASE),
            re.compile(r'mean\s*target\s*encoding', re.IGNORECASE),
        ],
    })


DEFAULT_PREPROCESSING_PATTERNS = PreprocessingPatterns()


# =============================================================================
# SEMANTIC EXTRACTION CONFIG
# =============================================================================

@dataclass
class SemanticExtractionConfig:
    """Configuration for adaptive semantic extraction."""
    
    # Model name for sentence embeddings
    sentence_model: str = "all-MiniLM-L6-v2"
    
    # Similarity threshold for matching candidates to canonical models
    similarity_threshold: float = 0.60
    
    # Minimum occurrences in non-citation context to keep a model
    min_non_citation_occurrences: int = 2
    
    # Ratio of non-citation mentions required
    non_citation_ratio_threshold: float = 0.50
    
    # ML-related substrings for filtering candidates
    ml_substrings: List[str] = field(default_factory=lambda: [
        'boost', 'bag', 'tree', 'forest', 'svm', 'vector', 'bayes',
        'neural', 'network', 'logistic', 'regression', 'neighbor', 
        'discriminant', 'gradient', 'knn', 'mlp', 'cart', 
        'rip', 'part', 'oner', 'rule', 'rotation', 'extra',
    ])


DEFAULT_SEMANTIC_CONFIG = SemanticExtractionConfig()


# =============================================================================
# MODEL DEFAULTS
# =============================================================================

@dataclass
class ModelDefaults:
    """Default hyperparameters for models when not extracted from paper."""
    
    # Random Forest
    rf_n_estimators: int = 200
    rf_max_depth: Optional[int] = None
    rf_min_samples_split: int = 2
    
    # Gradient Boosting / XGBoost / LightGBM / CatBoost
    gb_n_estimators: int = 100
    gb_learning_rate: float = 0.1
    gb_max_depth: int = 3
    
    # AdaBoost
    ada_n_estimators: int = 100
    ada_learning_rate: float = 1.0
    
    # Bagging
    bag_n_estimators: int = 50
    
    # SVM
    svm_c: float = 1.0
    svm_gamma: str = "scale"
    svm_kernel: str = "rbf"
    
    # KNN
    knn_n_neighbors: int = 5
    
    # Neural Network
    mlp_hidden_layers: tuple = (100,)
    mlp_max_iter: int = 500
    
    # Logistic Regression
    lr_max_iter: int = 1000
    lr_solver: str = "lbfgs"


DEFAULT_MODEL_PARAMS = ModelDefaults()


# =============================================================================
# EXTRACTION CONFIDENCE THRESHOLDS
# =============================================================================

@dataclass
class ConfidenceThresholds:
    """Thresholds for computing extraction confidence scores."""
    
    # Dataset detection
    dataset_exact_match: float = 0.95
    dataset_alias_match: float = 0.80
    dataset_partial_match: float = 0.50
    
    # Model detection
    model_table_extraction: float = 0.90
    model_semantic_match: float = 0.75
    model_rule_based: float = 0.60
    
    # Protocol detection
    protocol_explicit: float = 0.95  # "10-fold cross-validation"
    protocol_implicit: float = 0.70  # Inferred from context
    protocol_default: float = 0.40   # Using default (10-fold)
    
    # Hyperparameters
    hp_explicit: float = 0.90   # Clearly stated in paper
    hp_inferred: float = 0.50   # Inferred from context
    hp_default: float = 0.20    # Using defaults


DEFAULT_CONFIDENCE_THRESHOLDS = ConfidenceThresholds()


# =============================================================================
# UTILITY FUNCTIONS
# =============================================================================

def extract_hyperparameters(text: str, patterns: HyperparameterPatterns = None) -> Dict[str, any]:
    """
    Extract hyperparameters from paper text using configured patterns.
    Returns a dict of hyperparameter name -> extracted value.
    """
    if patterns is None:
        patterns = DEFAULT_HP_PATTERNS
    
    extracted = {}
    
    # Helper to extract first match from a list of patterns
    def extract_first_match(pattern_list: List[Pattern], text: str) -> Optional[str]:
        for pattern in pattern_list:
            match = pattern.search(text)
            if match:
                return match.group(1)
        return None
    
    # Extract each hyperparameter type
    hp_fields = [
        ('n_estimators', patterns.n_estimators, int),
        ('max_depth', patterns.max_depth, int),
        ('learning_rate', patterns.learning_rate, float),
        ('k_neighbors', patterns.k_neighbors, int),
        ('svm_c', patterns.svm_c, float),
        ('svm_gamma', patterns.svm_gamma, str),
        ('kernel', patterns.kernel, str),
        ('hidden_layers', patterns.hidden_layers, str),
        ('min_samples_split', patterns.min_samples_split, int),
        ('max_features', patterns.max_features, str),
    ]
    
    for name, pattern_list, cast_fn in hp_fields:
        value = extract_first_match(pattern_list, text)
        if value:
            try:
                # Handle special cases
                if name in ('svm_gamma', 'kernel', 'max_features', 'hidden_layers'):
                    val = value.lower() if isinstance(value, str) else value
                    # Normalize kernel names to sklearn format
                    if name == 'kernel' and val == 'polynomial':
                        val = 'poly'
                    extracted[name] = val
                else:
                    extracted[name] = cast_fn(value)
            except (ValueError, TypeError):
                extracted[name] = value  # Keep as string if cast fails
    
    return extracted


def detect_preprocessing(text: str, patterns: PreprocessingPatterns = None) -> Dict[str, str]:
    """
    Detect preprocessing strategies from paper text.
    Returns a dict with detected strategies for each preprocessing type.
    """
    if patterns is None:
        patterns = DEFAULT_PREPROCESSING_PATTERNS
    
    detected = {}
    
    def find_strategy(strategy_patterns: Dict[str, List[Pattern]], text: str) -> Optional[str]:
        for strategy_name, pattern_list in strategy_patterns.items():
            for pattern in pattern_list:
                if pattern.search(text):
                    return strategy_name
        return None
    
    # Detect each preprocessing type
    detected['imputation'] = find_strategy(patterns.imputation, text) or 'median'  # default
    detected['scaling'] = find_strategy(patterns.scaling, text) or 'standard'  # default
    detected['outliers'] = find_strategy(patterns.outliers, text) or 'none'  # default
    detected['encoding'] = find_strategy(patterns.encoding, text) or 'onehot'  # default
    
    return detected


def compute_extraction_confidence(
    blueprint: Dict,
    thresholds: ConfidenceThresholds = None
) -> Dict[str, float]:
    """
    Compute confidence scores for each extraction component.
    """
    if thresholds is None:
        thresholds = DEFAULT_CONFIDENCE_THRESHOLDS
    
    confidence = {}
    
    # Dataset confidence
    dataset = blueprint.get('dataset', {}).get('primary')
    if dataset:
        if 'uci' in dataset.lower():
            confidence['dataset'] = thresholds.dataset_exact_match
        else:
            confidence['dataset'] = thresholds.dataset_alias_match
    else:
        confidence['dataset'] = 0.0
    
    # Model confidence
    models = blueprint.get('models', {})
    mapped_count = len(models.get('mapped', []))
    detected_count = len(models.get('detected', []))
    
    if mapped_count > 0:
        if detected_count > 0:
            ratio = mapped_count / max(detected_count, 1)
            confidence['models'] = min(thresholds.model_table_extraction, ratio)
        else:
            confidence['models'] = thresholds.model_semantic_match
    else:
        confidence['models'] = 0.0
    
    # Protocol confidence
    protocols = blueprint.get('protocol', {}).get('detected', [])
    if protocols:
        # Check if protocol was explicitly detected or defaulted
        if 'kfold10' in protocols and len(protocols) == 1:
            # Could be default - check if there are ambiguous protocols
            if blueprint.get('protocol', {}).get('ambiguous'):
                confidence['protocol'] = thresholds.protocol_implicit
            else:
                confidence['protocol'] = thresholds.protocol_explicit
        else:
            confidence['protocol'] = thresholds.protocol_explicit
    else:
        confidence['protocol'] = thresholds.protocol_default
    
    # Hyperparameters confidence
    hp_extracted = blueprint.get('hyperparameters', {})
    if hp_extracted and len(hp_extracted) > 0:
        confidence['hyperparameters'] = thresholds.hp_explicit
    else:
        confidence['hyperparameters'] = thresholds.hp_default
    
    # Preprocessing confidence
    preprocessing = blueprint.get('preprocessing', {})
    explicit_count = sum(1 for v in preprocessing.values() if v != 'default')
    if explicit_count > 0:
        confidence['preprocessing'] = thresholds.hp_inferred * (explicit_count / 4)
    else:
        confidence['preprocessing'] = thresholds.hp_default
    
    # Overall confidence (weighted average)
    weights = {'dataset': 0.3, 'models': 0.3, 'protocol': 0.2, 'hyperparameters': 0.1, 'preprocessing': 0.1}
    confidence['overall'] = sum(confidence.get(k, 0) * w for k, w in weights.items())
    
    return {k: round(v, 3) for k, v in confidence.items()}

