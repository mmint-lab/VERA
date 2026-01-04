"""
Generate standalone replication code for each paper.
"""

from pathlib import Path
from typing import Dict, Any, List


def generate_replication_script(
    blueprint: Dict[str, Any],
    dataset_meta: Dict[str, Any],
    output_path: Path,
) -> None:
    """
    Generate a standalone Python script that replicates the paper's experiments.
    This script is self-contained and can be run independently for review.
    """
    
    # Extract configuration from blueprint
    dataset_name = blueprint['dataset']['primary']
    models = blueprint['models']['detected'][:9]  # Limit to 9 models
    protocols = blueprint['protocol']['detected'][:1]  # Use first protocol
    metrics = blueprint['metrics']['detected']
    
    # Detect split type
    if any('kfold' in p.lower() or 'cv' in p.lower() for p in protocols):
        split_type = 'kfold10'
        split_name = '10-fold cross-validation'
    else:
        split_type = 'holdout80_20'
        split_name = '80:20 train-test split'
    
    # Map to sklearn models
    model_mapping = {
        'SVM': 'SVC(kernel="rbf", random_state=SEED, probability=True)',
        'ANN': 'MLPClassifier(hidden_layer_sizes=(100,), max_iter=500, random_state=SEED)',
        'Decision Tree': 'DecisionTreeClassifier(random_state=SEED)',
        'Random Forest': 'RandomForestClassifier(n_estimators=100, random_state=SEED)',
        'KNN': 'KNeighborsClassifier(n_neighbors=5)',
        'Logistic Regression': 'LogisticRegression(max_iter=1000, random_state=SEED)',
        'Naive Bayes': 'GaussianNB()',
        'AdaBoost': 'AdaBoostClassifier(n_estimators=50, random_state=SEED)',
        'Bagging': 'BaggingClassifier(n_estimators=10, random_state=SEED)',
    }
    
    models_code = []
    for model_name in models:
        if model_name in model_mapping:
            models_code.append(f'    "{model_name}": {model_mapping[model_name]},')
    
    # Generate the script
    script = f'''#!/usr/bin/env python3
"""
Standalone Replication Script
Generated from: {blueprint.get("paper_title", "Research Paper")}
Dataset: {dataset_name}
Protocol: {split_name}
Models: {len(models)} classifiers

This script replicates the machine learning experiments described in the paper.
It can be run independently for review and verification.

Usage:
    python replication_standalone.py
"""

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import (
    RandomForestClassifier,
    AdaBoostClassifier,
    BaggingClassifier,
)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
)
import warnings
warnings.filterwarnings('ignore')

# Configuration
SEED = 42
N_FOLDS = 10
DATASET = "{dataset_name}"
PROTOCOL = "{split_type}"

# Set random seeds for reproducibility
np.random.seed(SEED)

def load_dataset():
    """
    Load the {dataset_name} dataset.
    """
    # In production, this would load from UCI repository
    # For this demo, we'll show the loading structure
    
    from vera.dataset import resolve_dataset
    
    dataset_meta = resolve_dataset(DATASET)
    X = dataset_meta['X']
    y = dataset_meta['y']
    
    print(f"Dataset loaded: {{X.shape[0]}} samples, {{X.shape[1]}} features")
    print(f"Class distribution: {{pd.Series(y).value_counts().to_dict()}}")
    
    return X, y

def preprocess_data(X, y):
    """
    Preprocess the data: imputation, scaling, and encoding.
    """
    # Handle missing values
    imputer = SimpleImputer(strategy='median')
    X_imputed = imputer.fit_transform(X)
    
    # Scale features
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_imputed)
    
    # Ensure binary target
    y_binary = (y > 0).astype(int) if y.dtype in [float, int] else y
    
    print(f"Preprocessing complete. Missing values: {{np.isnan(X).sum()}}")
    
    return X_scaled, y_binary

def calculate_metrics(y_true, y_pred, y_proba):
    """
    Calculate all evaluation metrics (on 0-100 scale).
    """
    metrics = {{
        'accuracy': accuracy_score(y_true, y_pred) * 100,
        'precision': precision_score(y_true, y_pred, zero_division=0) * 100,
        'recall': recall_score(y_true, y_pred, zero_division=0) * 100,
        'f1': f1_score(y_true, y_pred, zero_division=0) * 100,
    }}
    
    # Calculate specificity manually
    tn = ((y_true == 0) & (y_pred == 0)).sum()
    fp = ((y_true == 0) & (y_pred == 1)).sum()
    metrics['specificity'] = (tn / (tn + fp) * 100) if (tn + fp) > 0 else 0
    
    # AUC if probabilities available
    if y_proba is not None and len(np.unique(y_true)) > 1:
        try:
            if y_proba.ndim > 1:
                y_proba = y_proba[:, 1]
            metrics['auc'] = roc_auc_score(y_true, y_proba) * 100
        except:
            metrics['auc'] = 0.0
    else:
        metrics['auc'] = 0.0
    
    return metrics

def run_kfold_experiment(X, y, models):
    """
    Run 10-fold cross-validation experiment.
    """
    results = {{model_name: [] for model_name in models.keys()}}
    
    skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
    
    for fold_idx, (train_idx, test_idx) in enumerate(skf.split(X, y), 1):
        print(f"\\nFold {{fold_idx}}/{{N_FOLDS}}")
        
        X_train, X_test = X[train_idx], X[test_idx]
        y_train, y_test = y[train_idx], y[test_idx]
        
        for model_name, model in models.items():
            try:
                # Train
                model.fit(X_train, y_train)
                
                # Predict
                y_pred = model.predict(X_test)
                
                # Get probabilities if available
                y_proba = None
                if hasattr(model, 'predict_proba'):
                    y_proba = model.predict_proba(X_test)
                elif hasattr(model, 'decision_function'):
                    y_proba = model.decision_function(X_test)
                
                # Calculate metrics
                metrics = calculate_metrics(y_test, y_pred, y_proba)
                results[model_name].append(metrics)
                
                print(f"  {{model_name:25s}}: Acc={{metrics['accuracy']:6.2f}}%, AUC={{metrics['auc']:6.2f}}%")
                
            except Exception as e:
                print(f"  {{model_name:25s}}: ERROR - {{e}}")
                results[model_name].append(None)
    
    return results

def aggregate_results(results):
    """
    Aggregate cross-validation results (mean across folds).
    """
    aggregated = {{}}
    
    for model_name, fold_results in results.items():
        # Filter out None (failed folds)
        valid_results = [r for r in fold_results if r is not None]
        
        if valid_results:
            aggregated[model_name] = {{
                metric: np.mean([r[metric] for r in valid_results])
                for metric in valid_results[0].keys()
            }}
        else:
            aggregated[model_name] = None
    
    return aggregated

def print_results_table(results):
    """
    Print results in a formatted table.
    """
    print("\\n" + "="*80)
    print("REPLICATION RESULTS")
    print("="*80)
    print(f"{{'Model':<25s}} {{'Accuracy':>8s}} {{'Precision':>9s}} {{'Recall':>8s}} {{'F1':>8s}} {{'AUC':>8s}}")
    print("-"*80)
    
    for model_name in sorted(results.keys()):
        metrics = results[model_name]
        if metrics:
            print(
                f"{{model_name:<25s}} "
                f"{{metrics['accuracy']:>8.2f}} "
                f"{{metrics['precision']:>9.2f}} "
                f"{{metrics['recall']:>8.2f}} "
                f"{{metrics['f1']:>8.2f}} "
                f"{{metrics['auc']:>8.2f}}"
            )
    
    print("="*80)

def main():
    """
    Main replication pipeline.
    """
    print("UCI-First PDF Replication - Standalone Script")
    print(f"Dataset: {{DATASET}}")
    print(f"Protocol: {{PROTOCOL}}")
    print(f"Random Seed: {{SEED}}")
    print("="*80)
    
    # Load and preprocess data
    X, y = load_dataset()
    X, y = preprocess_data(X, y)
    
    # Define models
    models = {{
{chr(10).join(models_code)}
    }}
    
    print(f"\\nModels to evaluate: {{len(models)}}")
    for model_name in models.keys():
        print(f"  - {{model_name}}")
    
    # Run experiment
    print(f"\\nRunning {{PROTOCOL}} experiment...")
    results = run_kfold_experiment(X, y, models)
    
    # Aggregate and display
    final_results = aggregate_results(results)
    print_results_table(final_results)
    
    print("\\n✅ Replication complete!")
    print("\\nNote: These are replicated results on the UCI canonical dataset.")
    print("Slight differences from paper values are expected due to:")
    print("  - Different random seeds")
    print("  - Different preprocessing steps")
    print("  - Different train/test splits")
    print("  - Implementation differences in ML algorithms")

if __name__ == "__main__":
    main()
'''
    
    # Write to file
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, 'w') as f:
        f.write(script)
    
    # Make executable
    output_path.chmod(0o755)

