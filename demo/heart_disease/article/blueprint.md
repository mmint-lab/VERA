# Replication Blueprint

## Paper
- Title: Article
- Venue/Year: Unknown
- PDF: test_papers/HeartDiseaseProj.pdf
- Parsed Tables: 0 | Parsed Prose Segments: 22

## Datasets (UCI-first)
- Primary: Cleveland Heart Disease (UCI) (rows=297, features=13)
- Variant(s): None
- Missing-value policy: drop rows with nulls in ca/thal
- Class mapping: positive=1 -> heart disease present, negative=0 -> no disease

## Protocol
- Detected: kfold10, holdout70_30, holdout80_20
- Ambiguities: None detected

## Models
- Detected (paper): SVM, ANN, Random Forest, Logistic Regression, Naive Bayes, Bagging, KNN, JRip, Extra Trees, AdaBoost, Decision Tree, AdaBoost+LR, Bagging+LR, Bagging+REPTree, Stacking, Gradient Boosting, Voting, AdaBoost+DS, OneR, MLP
- Mapped (sklearn): Naive Bayes, Logistic Regression, SVM, KNN, AdaBoost+DS, AdaBoost+LR, Bagging+LR, Random Forest, JRip, Bagging+REPTree, AdaBoost, OneR, MLP, Bagging
- Feature selection: none

## Metrics
- Detected: precision, specificity, recall, f1, auc, accuracy
- Unit normalization: all in percentage points [0,100]

## Warnings & Assumptions
- None recorded