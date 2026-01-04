# Replication Benchmark Report

**Dataset:** Wisconsin Breast Cancer (Diagnostic, UCI) | **Protocol:** kfold10 | **E2E:** ✅

## Scores
- Extraction Quality (EQ): 1.00 — UCI dataset resolved and tables parsed
- Code Quality (CQ): 1.0 — ✅ Code executed successfully
- Results Match (RM): 0.82 — mean Δ=2.91pp, band pass=100.0%, τ=0.17
- End-to-End (E2E): 1.0

## Comparison: Paper vs Replication (`kfold10`)
| Model | Metric | Paper | Replicated | Δ (pp) | Within band? |
|---|---:|---:|---:|---:|:--:|
| Bagging | accuracy | 98.90 | 94.38 | -4.52 | ✅ |
| Bagging | auc | 99.30 | 98.37 | -0.93 | ✅ |
| Bagging | f1 | 98.80 | 92.08 | -6.72 | ✅ |
| Bagging | precision | 98.50 | 95.36 | -3.14 | ✅ |
| Bagging | recall | 97.70 | 89.57 | -8.13 | ✅ |
| Bagging | specificity | 98.60 | 97.19 | -1.41 | ✅ |
| Decision Tree | accuracy | 91.60 | 92.62 | +1.02 | ✅ |
| Decision Tree | auc | 95.00 | 92.00 | -3.00 | ✅ |
| Decision Tree | f1 | 93.00 | 90.07 | -2.93 | ✅ |
| Decision Tree | precision | 93.50 | 91.22 | -2.28 | ✅ |
| Decision Tree | recall | 93.70 | 89.61 | -4.09 | ✅ |
| Decision Tree | specificity | 94.60 | 94.39 | -0.21 | ✅ |
| Extra Trees | accuracy | 96.80 | 94.73 | -2.07 | ✅ |
| Extra Trees | auc | 99.30 | 98.74 | -0.56 | ✅ |
| Extra Trees | f1 | 98.00 | 92.47 | -5.53 | ✅ |
| Extra Trees | precision | 97.20 | 96.10 | -1.10 | ✅ |
| Extra Trees | recall | 98.30 | 89.57 | -8.73 | ✅ |
| Extra Trees | specificity | 98.50 | 97.77 | -0.73 | ✅ |
| Gradient Boosting | accuracy | 97.70 | 92.97 | -4.73 | ✅ |
| Gradient Boosting | auc | 98.30 | 98.02 | -0.28 | ✅ |
| Gradient Boosting | f1 | 98.30 | 89.70 | -8.60 | ✅ |
| Gradient Boosting | precision | 97.30 | 93.84 | -3.46 | ✅ |
| Gradient Boosting | recall | 96.80 | 86.73 | -10.07 | ✅ |
| Gradient Boosting | specificity | 97.30 | 96.63 | -0.67 | ✅ |
| KNN | accuracy | 96.50 | 95.08 | -1.42 | ✅ |
| KNN | auc | 97.30 | 99.02 | +1.72 | ✅ |
| KNN | f1 | 97.30 | 92.83 | -4.47 | ✅ |
| KNN | precision | 96.00 | 99.02 | +3.02 | ✅ |
| KNN | recall | 96.90 | 87.68 | -9.22 | ✅ |
| KNN | specificity | 97.70 | 99.44 | +1.74 | ✅ |
| Logistic Regression | accuracy | 96.00 | 97.54 | +1.54 | ✅ |
| Logistic Regression | auc | 97.30 | 99.47 | +2.17 | ✅ |
| Logistic Regression | f1 | 96.40 | 96.59 | +0.19 | ✅ |
| Logistic Regression | precision | 97.40 | 98.20 | +0.80 | ✅ |
| Logistic Regression | recall | 95.40 | 95.26 | -0.14 | ✅ |
| Logistic Regression | specificity | 95.10 | 98.88 | +3.78 | ✅ |
| Naive Bayes | accuracy | 97.30 | 93.15 | -4.15 | ✅ |
| Naive Bayes | auc | 97.90 | 98.56 | +0.66 | ✅ |
| Naive Bayes | f1 | 94.60 | 90.61 | -3.99 | ✅ |
| Naive Bayes | precision | 97.80 | 92.50 | -5.30 | ✅ |
| Naive Bayes | recall | 96.40 | 89.57 | -6.83 | ✅ |
| Naive Bayes | specificity | 95.20 | 95.26 | +0.06 | ✅ |
| Random Forest | accuracy | 96.90 | 95.08 | -1.82 | ✅ |
| Random Forest | auc | 98.90 | 98.40 | -0.50 | ✅ |
| Random Forest | f1 | 97.70 | 92.96 | -4.74 | ✅ |
| Random Forest | precision | 96.90 | 96.05 | -0.85 | ✅ |
| Random Forest | recall | 97.90 | 90.50 | -7.40 | ✅ |
| Random Forest | specificity | 97.80 | 97.76 | -0.04 | ✅ |
| SVM | accuracy | 97.70 | 97.54 | -0.16 | ✅ |
| SVM | auc | 96.50 | 99.56 | +3.06 | ✅ |
| SVM | f1 | 96.90 | 96.68 | -0.22 | ✅ |
| SVM | precision | 97.20 | 97.36 | +0.16 | ✅ |
| SVM | recall | 97.50 | 96.21 | -1.29 | ✅ |
| SVM | specificity | 96.10 | 98.33 | +2.23 | ✅ |
| Stacking | accuracy | 99.89 | 97.72 | -2.17 | ✅ |
| Stacking | auc | 100.00 | 99.51 | -0.49 | ✅ |
| Stacking | f1 | 100.00 | 96.90 | -3.10 | ✅ |
| Stacking | precision | 100.00 | 97.31 | -2.69 | ✅ |
| Stacking | recall | 100.00 | 96.67 | -3.33 | ✅ |
| Stacking | specificity | 99.90 | 98.32 | -1.58 | ✅ |
| Voting | accuracy | 99.20 | 97.72 | -1.48 | ✅ |
| Voting | auc | 100.00 | 99.51 | -0.49 | ✅ |
| Voting | f1 | 99.70 | 96.90 | -2.80 | ✅ |
| Voting | precision | 98.80 | 97.31 | -1.49 | ✅ |
| Voting | recall | 99.00 | 96.67 | -2.33 | ✅ |
| Voting | specificity | 98.90 | 98.32 | -0.58 | ✅ |
| XGBoost | accuracy | 98.20 | 93.68 | -4.52 | ✅ |
| XGBoost | auc | 99.10 | 97.79 | -1.31 | ✅ |
| XGBoost | f1 | 98.70 | 91.06 | -7.64 | ✅ |
| XGBoost | precision | 98.30 | 94.80 | -3.50 | ✅ |
| XGBoost | recall | 98.00 | 88.18 | -9.82 | ✅ |
| XGBoost | specificity | 98.60 | 96.90 | -1.70 | ✅ |

## Rank Agreement
- Kendall’s τ by metric: accuracy: 0.26, recall: 0.22, f1: 0.23, precision: 0.06, specificity: 0.19, auc: 0.08

## Plots
- Δ (pp) bar chart per model × metric — not generated (time budget).
- Slopegraph (Paper→Replicated) — not generated (time budget).

## Warnings & What to Improve
- No warnings logged.
- Validate hyper-parameter settings directly from the paper if available.
- Consider finer-grained feature-selection replication when source code is provided.