# Replication Benchmark Report

**Dataset:** Cleveland Heart Disease (UCI) | **Protocol:** kfold10 | **E2E:** ✅

## Scores
- Extraction Quality (EQ): 1.00 — UCI dataset resolved and tables parsed
- Code Quality (CQ): 1.0 — ✅ Code executed successfully
- Results Match (RM): 0.77 — mean Δ=8.33pp, band pass=88.9%, τ=0.21
- End-to-End (E2E): 1.0

## Comparison: Paper vs Replication (`kfold10`)
| Model | Metric | Paper | Replicated | Δ (pp) | Within band? |
|---|---:|---:|---:|---:|:--:|
| AdaBoost | accuracy | 71.43 | 82.15 | +10.72 | ✅ |
| AdaBoost | auc | 71.15 | 89.40 | +18.25 | ❌ |
| AdaBoost | f1 | 74.00 | 79.88 | +5.88 | ✅ |
| AdaBoost | precision | 74.00 | 83.54 | +9.54 | ✅ |
| AdaBoost | recall | 74.00 | 77.31 | +3.31 | ✅ |
| AdaBoost | specificity | - | 86.25 | - | - |
| CatBoost | accuracy | 81.32 | 80.46 | -0.86 | ✅ |
| CatBoost | auc | 81.24 | 89.85 | +8.61 | ✅ |
| CatBoost | f1 | 82.83 | 78.37 | -4.46 | ✅ |
| CatBoost | precision | 83.67 | 80.85 | -2.82 | ✅ |
| CatBoost | recall | 82.00 | 77.25 | -4.75 | ✅ |
| CatBoost | specificity | - | 83.12 | - | - |
| Decision Tree | accuracy | 79.12 | 74.06 | -5.06 | ✅ |
| Decision Tree | auc | 78.37 | 74.21 | -4.16 | ✅ |
| Decision Tree | f1 | 81.90 | 72.77 | -9.13 | ✅ |
| Decision Tree | precision | 78.18 | 71.24 | -6.94 | ✅ |
| Decision Tree | recall | 86.00 | 76.54 | -9.46 | ✅ |
| Decision Tree | specificity | - | 71.88 | - | - |
| Gradient Boosting | accuracy | 61.54 | 77.07 | +15.53 | ❌ |
| Gradient Boosting | auc | 61.05 | 85.95 | +24.90 | ❌ |
| Gradient Boosting | f1 | 65.35 | 74.99 | +9.64 | ✅ |
| Gradient Boosting | precision | 64.71 | 77.26 | +12.55 | ✅ |
| Gradient Boosting | recall | 66.00 | 75.05 | +9.05 | ✅ |
| Gradient Boosting | specificity | - | 78.75 | - | - |
| KNN | accuracy | 70.33 | 81.49 | +11.16 | ✅ |
| KNN | auc | 70.80 | 90.14 | +19.34 | ❌ |
| KNN | f1 | 70.97 | 77.58 | +6.61 | ✅ |
| KNN | precision | 76.74 | 86.49 | +9.75 | ✅ |
| KNN | recall | 66.00 | 71.43 | +5.43 | ✅ |
| KNN | specificity | - | 90.00 | - | - |
| LightGBM | accuracy | 71.43 | 81.79 | +10.36 | ✅ |
| LightGBM | auc | 70.49 | 87.85 | +17.36 | ✅ |
| LightGBM | f1 | 75.47 | 79.81 | +4.34 | ✅ |
| LightGBM | precision | 71.43 | 82.17 | +10.74 | ✅ |
| LightGBM | recall | 80.00 | 79.45 | -0.55 | ✅ |
| LightGBM | specificity | - | 83.75 | - | - |
| Logistic Regression | accuracy | 78.02 | 82.48 | +4.46 | ✅ |
| Logistic Regression | auc | 78.46 | 90.08 | +11.62 | ✅ |
| Logistic Regression | f1 | 78.72 | 80.47 | +1.75 | ✅ |
| Logistic Regression | precision | 84.09 | 83.49 | -0.60 | ✅ |
| Logistic Regression | recall | 74.00 | 78.85 | +4.85 | ✅ |
| Logistic Regression | specificity | - | 85.62 | - | - |
| Random Forest | accuracy | 68.13 | 81.84 | +13.71 | ✅ |
| Random Forest | auc | 67.05 | 90.40 | +23.35 | ❌ |
| Random Forest | f1 | 72.90 | 79.81 | +6.91 | ✅ |
| Random Forest | precision | 68.42 | 82.78 | +14.36 | ✅ |
| Random Forest | recall | 78.00 | 78.08 | +0.08 | ✅ |
| Random Forest | specificity | - | 85.00 | - | - |
| XGBoost | accuracy | 81.32 | 80.14 | -1.18 | ✅ |
| XGBoost | auc | 81.24 | 88.37 | +7.13 | ✅ |
| XGBoost | f1 | 82.83 | 77.51 | -5.32 | ✅ |
| XGBoost | precision | 83.67 | 81.46 | -2.21 | ✅ |
| XGBoost | recall | 82.00 | 75.88 | -6.12 | ✅ |
| XGBoost | specificity | - | 83.75 | - | - |

## Rank Agreement
- Kendall’s τ by metric: specificity: 1.00, f1: 0.09, auc: -0.03, precision: 0.09, recall: 0.15, accuracy: -0.06

## Plots
- Δ (pp) bar chart per model × metric — not generated (time budget).
- Slopegraph (Paper→Replicated) — not generated (time budget).

## Warnings & What to Improve
- No warnings logged.
- Validate hyper-parameter settings directly from the paper if available.
- Consider finer-grained feature-selection replication when source code is provided.