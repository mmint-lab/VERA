# Replication Blueprint

## Paper
- Title: Article
- Venue/Year: Unknown
- PDF: test_papers/cardiovasc.pdf
- Parsed Tables: 0 | Parsed Prose Segments: 25

## Datasets (UCI-first)
- Primary: Cleveland Heart Disease (UCI) (rows=297, features=13)
- Variant(s): None
- Missing-value policy: drop rows with nulls in ca/thal
- Class mapping: positive=1 -> heart disease present, negative=0 -> no disease

## Protocol
- Detected: kfold10
- Ambiguities: None detected

## Models
- Detected (paper): SVM, Random Forest, Logistic Regression, Naive Bayes, ANN, Decision Tree, KNN, JRip, Extra Trees, XGBoost, CatBoost, LightGBM, AdaBoost, Gradient Boosting, Linear Regression, MLP, Random Forest Classifier, Support Vector Classifier, LDA, AdaBoost with Decision Tree
- Mapped (sklearn): AdaBoost, CatBoost, Decision Tree, Gradient Boosting, KNN, LightGBM, Logistic Regression, Random Forest, XGBoost, Linear Regression, SVM, MLP, Random Forest Classifier, Support Vector Classifier, LDA, AdaBoost with Decision Tree, Extra Trees
- Feature selection: none

## Metrics
- Detected: specificity, f1, auc, precision, recall, accuracy
- Unit normalization: all in percentage points [0,100]

## Warnings & Assumptions
- None recorded