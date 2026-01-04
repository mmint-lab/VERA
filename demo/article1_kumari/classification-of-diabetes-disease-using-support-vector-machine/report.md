# Replication Benchmark Report

**Dataset:** Pima Indians Diabetes (UCI) | **Protocol:** kfold10 | **E2E:** ✅

## Scores
- Extraction Quality (EQ): 1.00 — UCI dataset resolved and tables parsed
- Code Quality (CQ): 1.0 — ✅ Code executed successfully
- Results Match (RM): 0.84 — mean Δ=12.14pp, band pass=66.7%, τ=1.00
- End-to-End (E2E): 1.0

## Comparison: Paper vs Replication (`kfold10`)
| Model | Metric | Paper | Replicated | Δ (pp) | Within band? |
|---|---:|---:|---:|---:|:--:|
| SVM | accuracy | 78.00 | 76.30 | -1.70 | ✅ |
| SVM | auc | - | 82.79 | - | - |
| SVM | f1 | - | 62.22 | - | - |
| SVM | precision | - | 71.10 | - | - |
| SVM | recall | 80.00 | 55.98 | -24.02 | ❌ |
| SVM | specificity | 76.50 | 87.20 | +10.70 | ✅ |

## Rank Agreement
- Kendall’s τ by metric: precision: 1.00, specificity: 1.00, f1: 1.00, accuracy: 1.00, auc: 1.00, recall: 1.00

## Plots
- Δ (pp) bar chart per model × metric — not generated (time budget).
- Slopegraph (Paper→Replicated) — not generated (time budget).

## Warnings & What to Improve
- No warnings logged.
- Validate hyper-parameter settings directly from the paper if available.
- Consider finer-grained feature-selection replication when source code is provided.