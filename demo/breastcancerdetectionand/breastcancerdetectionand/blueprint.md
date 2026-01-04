# Replication Blueprint

## Paper
- Title: BreastCancerDetectionand
- Venue/Year: Unknown
- PDF: test_papers/breastcancer.pdf
- Parsed Tables: 0 | Parsed Prose Segments: 20

## Datasets (UCI-first)
- Primary: Wisconsin Breast Cancer (Diagnostic, UCI) (rows=569, features=30)
- Variant(s): None
- Missing-value policy: scikit-learn proxy (no missing values)
- Class mapping: positive=malignant=1, benign=0 (remapped from sklearn proxy), negative=None

## Protocol
- Detected: kfold10
- Ambiguities: None detected

## Models
- Detected (paper): Random Forest, Logistic Regression, Naive Bayes, Bagging, Voting, Stacking, Gradient Boosting, SVM, ANN, Decision Tree, Extra Trees, KNN, XGBoost, OneR, MLP, Adaptive Boosting
- Mapped (sklearn): Naive Bayes, SVM, Decision Tree, Random Forest, Logistic Regression, XGBoost, Gradient Boosting, KNN, Bagging, Extra Trees, Voting, Stacking, OneR, MLP, Adaptive Boosting
- Feature selection: none

## Metrics
- Detected: accuracy, recall, f1, precision, specificity, auc
- Unit normalization: all in percentage points [0,100]

## Warnings & Assumptions
- None recorded