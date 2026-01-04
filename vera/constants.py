"""
Constant definitions, alias maps, and heuristic patterns for the replication bot.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Dict, Pattern

# Canonical metric names in preferred order for reporting.
CANONICAL_METRICS = [
    "accuracy",
    "recall",
    "specificity",
    "precision",
    "f1",
    "auc",
]

# Aliases for metrics as found in PDFs; map lowercase token -> canonical metric.
METRIC_ALIASES: Dict[str, str] = {
    "acc": "accuracy",
    "accuracy": "accuracy",
    "classification accuracy": "accuracy",
    "overall accuracy": "accuracy",
    "precision": "precision",
    "ppv": "precision",
    "positive predictive value": "precision",
    "recall": "recall",
    "sensitivity": "recall",
    "tpr": "recall",
    "true positive rate": "recall",
    "specificity": "specificity",
    "tnr": "specificity",
    "true negative rate": "specificity",
    "f1": "f1",
    "f1-score": "f1",
    "f1 score": "f1",
    "f-measure": "f1",
    "f-score": "f1",
    "fmeasure": "f1",
    "fscore": "f1",
    "auc": "auc",
    "auroc": "auc",
    "roc area": "auc",
    "rocarea": "auc",
    "roc-auc": "auc",
    "roc auc": "auc",
}

# Model alias mapping to canonical model labels.
MODEL_ALIASES: Dict[str, str] = {
    "svm": "SVM",
    "svc": "SVM",
    "support vector machine": "SVM",
    "support vector": "SVM",
    "support vector classifier": "SVM",
    "smo": "SVM",
    "jrip": "JRip",
    "ripper": "JRip",
    "ann": "ANN",
    "mlp": "ANN",
    "neural": "ANN",
    "neural network": "ANN",
    "multilayer perceptron": "ANN",
    "decision tree": "Decision Tree",
    "cart": "Decision Tree",
    "j48": "Decision Tree",
    "c4.5": "Decision Tree",
    "dtc": "Decision Tree",
    "decisiontreeclassifier": "Decision Tree",
    "random forest": "Random Forest",
    "rf": "Random Forest",
    "rfc": "Random Forest",
    "randomforestclassifier": "Random Forest",
    "extra trees": "Extra Trees",
    "etc": "Extra Trees",
    "extratreesclassifier": "Extra Trees",
    "logistic regression": "Logistic Regression",
    "lr": "Logistic Regression",
    "logit": "Logistic Regression",
    "logisticregression": "Logistic Regression",
    "knn": "KNN",
    "knc": "KNN",
    "k-nn": "KNN",
    "k nearest neighbours": "KNN",
    "k-nearest neighbors": "KNN",
    "kneighborsclassifier": "KNN",
    "naive bayes": "Naive Bayes",
    "nb": "Naive Bayes",
    "gnb": "Naive Bayes",
    "gaussian nb": "Naive Bayes",
    "xgboost": "XGBoost",
    "xgb": "XGBoost",
    "xgbc": "XGBoost",
    "xgbrfclassifier": "XGBoost",
    "xgbrf": "XGBoost",
    "catboost": "CatBoost",
    "catboostclassifier": "CatBoost",
    "lightgbm": "LightGBM",
    "lightgbmclassifier": "LightGBM",
    "lgbm": "LightGBM",
    "ada boost": "AdaBoost",
    "adaboost": "AdaBoost",
    "adaboostm1": "AdaBoost",
    "adaboostclassifier": "AdaBoost",
    "adaboostm1+lr": "AdaBoost+LR",
    "adaboostm1+ds": "AdaBoost+DS",  
    "adaboostm1+d s": "AdaBoost+DS",
    "adaboostm1+d": "AdaBoost+DS",
    "bagging": "Bagging",
    "bagging+lr": "Bagging+LR",
    "bagging+reptree": "Bagging+REPTree",
    "voting": "Voting",
    "voting classifier": "Voting",
    "stacking": "Stacking",
    "stack": "Stacking",
    "boosting": "Gradient Boosting",
    "jrip": "JRip",
    "ripper": "JRip",
    "ibk": "KNN",
    "ibk/knn": "KNN",
}

# Dataset aliases (lowercase) to canonical dataset names.
DATASET_ALIASES: Dict[str, str] = {
    "cleveland heart": "Cleveland Heart Disease (UCI)",
    "cleveland heart disease": "Cleveland Heart Disease (UCI)",
    "cardiovascular": "Cleveland Heart Disease (UCI)",
    "cardiovascular disease": "Cleveland Heart Disease (UCI)",
    "cvd": "Cleveland Heart Disease (UCI)",
    "heart disease": "Cleveland Heart Disease (UCI)",
    "statlog heart": "Statlog Heart (UCI)",
    "wisconsin diagnostic breast": "Wisconsin Breast Cancer (Diagnostic, UCI)",
    "wisconsin breast cancer": "Wisconsin Breast Cancer (Diagnostic, UCI)",
    "breast cancer wisconsin (diagnostic)": "Wisconsin Breast Cancer (Diagnostic, UCI)",
    "breast cancer wisconsin": "Wisconsin Breast Cancer (Diagnostic, UCI)",
    "pima": "Pima Indians Diabetes (UCI)",
    "pima indians diabetes": "Pima Indians Diabetes (UCI)",
    "iris": "Iris (UCI)",
    "wine": "Wine (UCI)",
    "parkinson": "Parkinsons (UCI)",
    "parkinson's": "Parkinsons (UCI)",
    "parkinsons": "Parkinsons (UCI)",
}

# Regex patterns for split detection.
SPLIT_PATTERNS: Dict[str, Pattern[str]] = {
    "kfold10": re.compile(r"(10[-\s]*fold|ten[-\s]*fold).*cross", re.IGNORECASE),
    "kfold5": re.compile(r"(5[-\s]*fold|five[-\s]*fold).*cross", re.IGNORECASE),
    "kfold3": re.compile(r"(3[-\s]*fold|three[-\s]*fold).*cross", re.IGNORECASE),
    "holdout70_30": re.compile(r"70\s*[:/]\s*30|70\%.*train.*30\%.*test", re.IGNORECASE),
    "holdout80_20": re.compile(r"80\s*[:/]\s*20|80\%.*train.*20\%.*test", re.IGNORECASE),
    "holdout90_10": re.compile(r"90\s*[:/]\s*10|90\%.*train.*10\%.*test", re.IGNORECASE),
}

# Feature selection alias map.
FEATURE_SELECTION_ALIASES: Dict[str, str] = {
    "chi": "chi2",
    "chi-square": "chi2",
    "χ²": "chi2",
    "mutual information": "mi",
    "mifs": "mi",
    "relieff": "relieff",
    "rfe": "rfe",
    "recursive feature elimination": "rfe",
    "l1": "l1",
    "lasso": "l1",
    "elasticnet": "l1",
    "genetic": "approximate_metaheuristic",
    "pso": "approximate_metaheuristic",
    "jellyfish": "approximate_metaheuristic",
    "metaheuristic": "approximate_metaheuristic",
}


# Note: ScoreWeights and DEFAULT_SCORE_WEIGHTS are now in config.py
# Keeping this import for backward compatibility
from .config import ScoreWeights, DEFAULT_SCORE_WEIGHTS

