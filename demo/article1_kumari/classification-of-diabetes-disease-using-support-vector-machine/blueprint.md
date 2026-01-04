# Replication Blueprint

## Paper
- Title: Classification Of Diabetes Disease Using Support Vector Machine
- Venue/Year: Unknown
- PDF: test_papers/article1.pdf
- Parsed Tables: 2 | Parsed Prose Segments: 5

## Datasets (UCI-first)
- Primary: Pima Indians Diabetes (UCI) (rows=768, features=8)
- Variant(s): None
- Missing-value policy: no explicit policy (dataset has no missing values)
- Class mapping: positive=1 -> tested positive for diabetes, negative=0 -> tested negative

## Protocol
- Detected: kfold10
- Ambiguities: None detected

## Models
- Detected (paper): SVM, ANN, Decision Tree, Random Forest, Naive Bayes, Logistic Regression
- Mapped (sklearn): SVM
- Feature selection: none

## Metrics
- Detected: specificity, f1, accuracy, recall, auc
- Unit normalization: all in percentage points [0,100]

## Warnings & Assumptions
- None recorded