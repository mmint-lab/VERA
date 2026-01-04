# Replication Benchmark Report

**Dataset:** Cleveland Heart Disease (UCI) | **Protocol:** kfold10 | **E2E:** ✅

## Scores
- Extraction Quality (EQ): 1.00 — UCI dataset resolved and tables parsed
- Code Quality (CQ): 1.0 — ✅ Code executed successfully
- Results Match (RM): 0.82 — mean Δ=4.21pp, band pass=98.3%, τ=0.22
- End-to-End (E2E): 1.0

## Comparison: Paper vs Replication (`kfold10`)
| Model | Metric | Paper | Replicated | Δ (pp) | Within band? |
|---|---:|---:|---:|---:|:--:|
| AdaBoost+DS | accuracy | 82.84 | 83.17 | +0.33 | ✅ |
| AdaBoost+DS | auc | 88.80 | 88.95 | +0.15 | ✅ |
| AdaBoost+DS | f1 | 82.80 | 81.29 | -1.51 | ✅ |
| AdaBoost+DS | precision | 82.90 | 83.33 | +0.43 | ✅ |
| AdaBoost+DS | recall | 82.80 | 80.33 | -2.47 | ✅ |
| AdaBoost+DS | specificity | 87.00 | 85.62 | -1.38 | ✅ |
| AdaBoost+LR | accuracy | 84.82 | 80.20 | -4.62 | ✅ |
| AdaBoost+LR | auc | 86.00 | 86.65 | +0.65 | ✅ |
| AdaBoost+LR | f1 | 84.80 | 76.95 | -7.85 | ✅ |
| AdaBoost+LR | precision | 85.00 | 82.36 | -2.64 | ✅ |
| AdaBoost+LR | recall | 84.80 | 73.08 | -11.72 | ✅ |
| AdaBoost+LR | specificity | 90.00 | 86.25 | -3.75 | ✅ |
| Bagging+LR | accuracy | 84.49 | 83.48 | -1.01 | ✅ |
| Bagging+LR | auc | 91.00 | 90.10 | -0.90 | ✅ |
| Bagging+LR | f1 | 84.50 | 81.49 | -3.01 | ✅ |
| Bagging+LR | precision | 84.50 | 84.61 | +0.11 | ✅ |
| Bagging+LR | recall | 84.50 | 79.51 | -4.99 | ✅ |
| Bagging+LR | specificity | 88.00 | 86.88 | -1.12 | ✅ |
| Bagging+REPTree | accuracy | - | 79.14 | - | - |
| Bagging+REPTree | auc | - | 87.03 | - | - |
| Bagging+REPTree | f1 | 19.70 | 76.62 | +56.92 | ❌ |
| Bagging+REPTree | precision | 81.20 | 80.34 | -0.86 | ✅ |
| Bagging+REPTree | recall | 81.19 | 75.11 | -6.08 | ✅ |
| Bagging+REPTree | specificity | 88.60 | 82.50 | -6.10 | ✅ |
| JRip | accuracy | 74.92 | 74.34 | -0.57 | ✅ |
| JRip | auc | 75.50 | 78.93 | +3.43 | ✅ |
| JRip | f1 | 74.90 | 71.91 | -2.99 | ✅ |
| JRip | precision | 74.90 | 72.73 | -2.17 | ✅ |
| JRip | recall | 74.90 | 72.86 | -2.04 | ✅ |
| JRip | specificity | 78.00 | 75.62 | -2.38 | ✅ |
| KNN | accuracy | 76.90 | 81.49 | +4.60 | ✅ |
| KNN | auc | 76.40 | 90.14 | +13.74 | ✅ |
| KNN | f1 | 76.90 | 77.58 | +0.68 | ✅ |
| KNN | precision | 76.90 | 86.49 | +9.59 | ✅ |
| KNN | recall | 76.90 | 71.43 | -5.47 | ✅ |
| KNN | specificity | 79.00 | 90.00 | +11.00 | ✅ |
| Logistic Regression | accuracy | 84.82 | 82.48 | -2.34 | ✅ |
| Logistic Regression | auc | 90.90 | 90.08 | -0.82 | ✅ |
| Logistic Regression | f1 | 84.70 | 80.47 | -4.23 | ✅ |
| Logistic Regression | precision | 85.00 | 83.49 | -1.51 | ✅ |
| Logistic Regression | recall | 84.80 | 78.85 | -5.95 | ✅ |
| Logistic Regression | specificity | 90.00 | 85.62 | -4.38 | ✅ |
| Naive Bayes | accuracy | 83.83 | 83.17 | -0.66 | ✅ |
| Naive Bayes | auc | 90.70 | 89.87 | -0.83 | ✅ |
| Naive Bayes | f1 | 83.80 | 80.79 | -3.01 | ✅ |
| Naive Bayes | precision | 83.80 | 84.56 | +0.76 | ✅ |
| Naive Bayes | recall | 83.80 | 78.02 | -5.78 | ✅ |
| Naive Bayes | specificity | 87.00 | 87.50 | +0.50 | ✅ |
| Random Forest | accuracy | 81.85 | 81.84 | -0.01 | ✅ |
| Random Forest | auc | 89.70 | 90.40 | +0.70 | ✅ |
| Random Forest | f1 | 81.80 | 79.81 | -1.99 | ✅ |
| Random Forest | precision | 81.80 | 82.78 | +0.98 | ✅ |
| Random Forest | recall | 81.80 | 78.08 | -3.72 | ✅ |
| Random Forest | specificity | 85.00 | 85.00 | +0.00 | ✅ |
| SVM | accuracy | 85.15 | 81.84 | -3.31 | ✅ |
| SVM | auc | 84.70 | 89.98 | +5.28 | ✅ |
| SVM | f1 | 85.10 | 79.42 | -5.68 | ✅ |
| SVM | precision | 85.20 | 83.01 | -2.19 | ✅ |
| SVM | recall | 85.10 | 77.31 | -7.79 | ✅ |
| SVM | specificity | 90.00 | 85.62 | -4.38 | ✅ |

## Rank Agreement
- Kendall’s τ by metric: precision: 0.18, specificity: 0.03, recall: 0.27, f1: 0.29, auc: 0.33, accuracy: 0.24

## Plots
- Δ (pp) bar chart per model × metric — not generated (time budget).
- Slopegraph (Paper→Replicated) — not generated (time budget).

## Warnings & What to Improve
- No warnings logged.
- Validate hyper-parameter settings directly from the paper if available.
- Consider finer-grained feature-selection replication when source code is provided.