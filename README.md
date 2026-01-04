# VERA: Verification Engine for Reproducible Analysis

> **Proof-of-Concept Demo** | Autonomous ML paper replication for UCI-based studies

VERA is a proof-of-concept tool demonstrating automated extraction and replication of machine learning experiments from research paper PDFs. It uses UCI canonical datasets and generates comprehensive comparison reports with zero user intervention during execution.

This demo showcases the feasibility of autonomous scientific replication. Currently supports tabular ML papers using UCI datasets.

## What VERA Does

1. **Extracts** experiment details from PDFs using hybrid rule-based + adaptive NLP
2. **Resolves** UCI canonical datasets automatically (Cleveland, WBC, Pima, etc.)
3. **Replicates** benchmarks with proper cross-validation and deterministic seeding
4. **Compares** results with 4-component scoring (EQ, CQ, RM, E2E)
5. **Generates** comprehensive reports with visualizations

---

## Quick Start

### Option 1: Web Interface (Recommended for Demos)

```bash
# 1. Install dependencies
pip install -r requirements-web.txt
cd frontend && npm install && cd ..

# 2. Start backend (in one terminal)
python -m vera web

# 3. Start frontend (in another terminal)
cd frontend && npm run dev

# 4. Open browser at http://localhost:5173
```

### Option 2: Command Line Interface

```bash
# 1. Setup environment (one-time)
conda create -n vera python=3.12 -y
conda activate vera
pip install -r requirements.txt

# 2. Run demo - replicate a paper
python -m vera --pdf test_papers/HeartDiseaseProj.pdf --output_dir demo/heart_disease

# 3. View comprehensive report
open demo/heart_disease/article/COMPREHENSIVE_REPORT.html
```

**What you'll see:**
- 10 ML models extracted from PDF
- 60 benchmark values automatically parsed
- Full replication with scikit-learn
- Interactive visualizations comparing paper vs. replicated results
- 100% extraction accuracy, 80%+ replication match

---

## Demo Results (4 Papers)

This proof-of-concept has been validated on 5 research papers:

- **Perfect Extraction** (EQ = 1.0): 32 models across 4 papers  
- **Native Library Integration**: XGBoost, LightGBM, CatBoost when available  
- **Average RM Score**: 82% match quality  
- **Complete Transparency**: Reviewable code, comprehensive documentation  

### Quick Access

| What | Where |
|------|-------|
| **Web Dashboard** | `http://localhost:5173` (after starting servers) |
| **Interactive Report** | `demo/heart_disease/article/COMPREHENSIVE_REPORT.html` |
| **Generated Code** | `demo/heart_disease/article/replication_standalone.py` |
| **Results JSON** | `demo/heart_disease/article/results.json` |

---

## Project Structure

```
vera/                     # Core package
├── __init__.py
├── __main__.py           # Entry point (python -m vera)
├── cli.py                # Command-line interface
├── web.py                # Web server launcher
├── extraction.py         # PDF extraction logic
├── adaptive_extraction.py # Semantic NLP matching
├── dataset.py            # UCI dataset resolution
├── protocols.py          # Model registry + execution
├── comparison.py         # Scoring system
├── config.py             # Centralized configuration
├── code_generation.py    # Standalone script generation
├── visualization.py      # Charts and heatmaps
└── reporting.py          # Report generation

frontend/                 # React web dashboard
backend/                  # FastAPI server
demo/                     # Pre-run demo outputs
test_papers/              # Sample research papers
```

---

## Usage

### Basic Replication

```bash
# Runs only models found in the paper (default: --models auto)
python -m vera --pdf path/to/paper.pdf --output_dir output/
```

### With Options

```bash
# Specify particular models
python -m vera \
  --pdf test_papers/HeartDiseaseProj.pdf \
  --models "SVM,Logistic Regression,Random Forest" \
  --split kfold10 \
  --seed 42 \
  --output_dir demo/heart_disease

# Run all available models (not just paper models)
python -m vera --pdf paper.pdf --models all --output_dir output/
```

### Web Interface

```bash
python -m vera web
```

---

## Output Artifacts

Each run generates:
1. **COMPREHENSIVE_REPORT.html**: Interactive report with everything
2. **blueprint.md**: Extracted experiment details
3. **report.md**: Human-readable comparison report
4. **results.json**: Machine-readable structured output
5. **log.txt**: Complete execution trace
6. **replication_standalone.py**: Reviewable replication code
7. **figures/**: Visualizations (heatmaps, delta charts)

---

## Supported

### Datasets (UCI-First)
Cleveland Heart Disease, Wisconsin Breast Cancer, Statlog Heart, Iris, Wine, Parkinsons

### Models (14+)
SVM, ANN (MLP), Decision Tree, Random Forest, KNN, Logistic Regression, Naive Bayes, AdaBoost, Bagging, Gradient Boosting, XGBoost, LightGBM, CatBoost

### Metrics
Accuracy, Precision, Recall, Specificity, F1-Score, AUC

### Protocols
K-fold CV (configurable), Holdout validation

---

## Scoring System

| Score | Description |
|-------|-------------|
| **EQ** | Extraction Quality: How well details were extracted from PDF |
| **CQ** | Code Quality: Whether generated code executed successfully |
| **RM** | Results Match: How close replicated results are to paper (0-100%) |
| **E2E** | End-to-End: Whether the full pipeline succeeded |

---

## Documentation

| Document | Purpose |
|----------|---------|
| **[BLOG_V3.md](BLOG_V3.md)** | Main blog post with results and vision |
| **[TECHNICAL_BLOG.md](TECHNICAL_BLOG.md)** | Technical deep-dive (7 challenges solved) |

---

## Requirements

- Python 3.11+
- pdfplumber, scikit-learn, pandas, matplotlib, numpy
- sentence-transformers, torch (for adaptive NLP)
- Optional: xgboost, lightgbm, catboost (improves RM scores)

```bash
pip install -r requirements.txt
```

---

## Current Limitations

This is a proof-of-concept with specific constraints:

- **UCI datasets only**: Papers must use standard UCI datasets
- **Tabular ML only**: No deep learning (PyTorch/TensorFlow)
- **Machine-readable PDFs**: No OCR for scanned documents
- **Binary classification focus**: Limited multi-class support

See the Future Enhancements section in TECHNICAL_BLOG.md for planned improvements.

---

## License

Academic research tool. Not for clinical use.

**Contact**: andre.chu@utah.edu
