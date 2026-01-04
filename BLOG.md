# Autonomous Replication Agents: Tackling the Scientific Reproducibility Crisis with a Verification Engine for Reproducible Analysis (VERA)

> **Proof-of-Concept Demo** | VERA

*An autonomous agent demonstrating the feasibility of extracting, replicating, and validating machine learning experiments from research papers without manual coding or human intervention.*

**Authors**: Andre Chu¹'² and Warren Pettine¹'²'³'⁴  
**Date**: November 2025

---

## The Reproducibility Crisis: A Problem We Cannot Ignore

Research reproducibility is a significant challenge across multiple disciplines, affecting the efficiency and reliability of scientific progress. When published research cannot be independently replicated, it leads to substantial inefficiencies: research funding may be directed toward findings that lack robustness, medical treatments may be developed based on preclinical studies with limited reproducibility, and policy decisions may rely on analyses that do not withstand independent verification. 

The scale is significant: PLOS Biology estimates **more than half of U.S. preclinical biomedical research** may be irreproducible, corresponding to roughly **$28 billion annually**. The Princeton "Leakage and the Reproducibility Crisis" project identified data-leakage errors affecting **648 ML-based studies**. In one case study, correcting leakage revealed that complex models no longer outperformed simple baselines and influential papers' main findings did not hold. Psychology's Reproducibility Project found that fewer than 40% of landmark studies could be independently verified. The challenge is widespread across disciplines, highlighting the need for systematic approaches to verification.

**What if we could automate the replication process itself?**

To address the need for systemic verification, we set out to build VERA (Verification Engine for Reproducible Analysis): an AI agent that handles the entire verification pipeline autonomously.

## Our Solution: Automated Machine Learning Replication at Scale

VERA transforms the replication process from a weeks-long manual task into a ~35-second automated pipeline. VERA reads a research paper PDF and independently executes the complete verification workflow: understanding what experiments were run, recreating them with the same datasets and models, and producing a comprehensive comparison report.

The core innovation is **end-to-end automation without human intervention**. A researcher simply provides a PDF; VERA handles extraction (identifying datasets, models, and protocols), execution (downloading data, training models, calculating metrics), and validation (comparing replicated results against paper claims). No manual coding. No expert ML knowledge required. VERA generates reviewable code showing exactly what it executed, eliminating any ambiguity about "how was this done."

This creates a fundamental shift in how reproducibility works. Instead of replication being a manual bottleneck that gatekeeps scientific progress, it becomes an automated verification step as routine as running a spellchecker. The vision is simple: make reproducibility checks fast, transparent, and accessible enough to become standard practice in scientific publishing.

## Why We Built It

### The Current State of Peer Review

Peer review currently relies on reviewers manually assessing papers without systematically replicating computational results. Manual replication requires ML expertise, software engineering skills, significant time investment, and access to datasets and compute resources. New researchers, in particular, face steep barriers when trying to verify published results they want to build upon. The result is wasted research effort chasing irreproducible findings and slow scientific progress as the field cannot efficiently build on questionable foundations.

### The Technical Challenge

While tools exist for specific aspects of reproducibility (e.g., container systems like Docker for environment replication, code repositories like GitHub for sharing implementations, benchmark platforms like Papers With Code for tracking results), end-to-end verification remains manual and time-intensive. Research papers contain all the information needed for replication (dataset names, model architectures, evaluation protocols, benchmark values), but extracting and operationalizing this information typically requires ML expertise and substantial time investment. VERA addresses this challenge by combining intelligent extraction with automated execution, enabling verification at scale.

### The Vision

This proof-of-concept demonstrates feasibility for a new approach to scientific publishing. Imagine submitting a paper to a conference and receiving an automated replication report alongside traditional peer reviews. Picture journals requiring automated verification before publication, with a "Verified Reproducible" badge for papers that pass. Consider researchers conducting literature reviews across hundreds of papers, automatically verifying which claims hold up and which do not. The future we are building makes reproducibility the default, not the exception.

## How We Achieved End-to-End Automation

VERA combines several technical innovations to achieve autonomous replication.

**Adaptive NLP extraction.** Uses transformer-based semantic matching (sentence-transformers) to detect ML models in diverse paper formats, handling abbreviations like "SMO" to SVM and "XGBRF" to XGBoost through semantic similarity rather than exhaustive pattern matching.

**UCI-first dataset resolution.** Automatically identifies and downloads canonical UCI repository versions of datasets, enabling replication on standardized, publicly available data sources.

**Intelligent model mapping.** Understands ensemble semantics (e.g., "AdaBoost+LR" becomes `AdaBoostClassifier(estimator=LogisticRegression())`) and maps paper terminology to correct scikit-learn implementations.

**Native boosting library integration.** Dynamically integrates XGBoost, LightGBM, and CatBoost when available, achieving +4-5% higher replication accuracy on papers using these algorithms compared to scikit-learn approximations.

**Hyperparameter extraction.** Automatically extracts model hyperparameters (learning rate, n_estimators, max_depth, k_neighbors, etc.) from paper text using 30+ regex patterns, improving RM scores by matching paper-specific configurations.

**Preprocessing detection.** Identifies data preprocessing strategies (imputation: mean/median/knn, scaling: standard/minmax/robust, outlier handling: IQR/z-score) from paper methodology sections.

**Extraction confidence scoring.** Quantifies reliability of each extracted component (dataset: 0-95%, models: 0-90%, protocol: 0-95%) enabling users to identify extraction uncertainty.

**Reproducibility by default.** Enforces fixed random seeds, deterministic data splits, and stratified cross-validation, ensuring that running the same paper twice produces identical results.

**Transparent code generation.** Generates standalone Python scripts (~250 lines) for each processed paper, allowing researchers to review, modify, and re-run the exact code used for replication.

**Interactive web interface.** Modern React-based dashboard for exploring demo results with visualizations, three-way comparison views, and detailed metric breakdowns.

Together, these features enable fully autonomous replication without sacrificing transparency or rigor. VERA does not just automate execution; it automates understanding, translating paper descriptions into executable, reviewable code.

## How It Works: A Simple Walkthrough

### The User Experience

Getting started is simple: just provide a PDF path. VERA handles everything else, including parsing the PDF, extracting experiment details, resolving datasets, mapping models, executing training, and generating reports. Behind the scenes, VERA performs hybrid extraction combining rule-based table parsing with adaptive semantic text analysis, resolves dataset names to canonical UCI versions, instantiates proper scikit-learn model implementations, runs the complete training and evaluation pipeline, and generates comprehensive artifacts including HTML reports, standalone scripts, and visualizations.

### A Quick Example: Heart Disease Paper


To give a sense of VERA in action, we will walk through the replication of a real research paper on heart disease classification. The paper tests 10 machine learning models using 10-fold cross-validation on the Cleveland Heart Disease dataset. Run the replication with a single command:

```bash
python -m vera --pdf test_papers/HeartDiseaseProj.pdf --output_dir demo/heart_disease --seed 42
```

In **~35 seconds**, VERA generates a comprehensive HTML report showing all 10 models extracted with paper vs. replicated accuracy comparisons, a standalone Python script (~250 lines) with all replication code, machine-readable JSON with 60 benchmark comparisons, five publication-quality visualizations (heatmaps, delta charts), and a detailed blueprint of the extracted experiment configuration.

### Clear, Interactive Output

The comprehensive report provides everything a reviewer needs: side-by-side comparison of paper vs. replicated results, model-by-model delta analysis with color-coded match quality, interactive visualizations that highlight discrepancies, complete extraction blueprint showing what was detected, and links to all generated artifacts including reviewable code. Open `demo/heart_disease/article/COMPREHENSIVE_REPORT.html` to see the full interactive report. Every artifact is human-reviewable; transparency is a feature, not a bug.

## Same Paper, Greater Depth

The previous section showed what VERA produces. Now let us go stage-by-stage through exactly **how** it produced those results, using the same heart disease paper as our example.


### The Paper

**Paper**: "Heart Disease Risk Prediction Using Machine Learning Classifiers"  
**Venue**: MDPI Applied Sciences, 2021  
**Challenge**: The paper tests 10 different classifiers using 10-fold cross-validation on the Cleveland Heart Disease dataset, reporting 6 performance metrics per model (60 benchmark values total). The models include complex ensemble combinations like AdaBoost with Logistic Regression and Bagging with REPTree. This is an ideal test case because it is published, well-documented, uses a public UCI dataset, and includes enough complexity (ensembles, multiple metrics) to stress-test VERA.

### Stage 1: Autonomous Extraction

VERA analyzed the 10-page PDF and extracted:

```
✅ Dataset: Cleveland Heart Disease (UCI), 297 samples, 13 features
✅ Protocol: 10-fold stratified cross-validation  
✅ Models: 10 classifiers detected
   • Naive Bayes, Logistic Regression, SVM (SMO), KNN (IBk)
   • Random Forest, Decision Tree, JRip (rule learner)
   • AdaBoost + Decision Stump
   • AdaBoost + Logistic Regression
   • Bagging + Logistic Regression
   • Bagging + REPTree
✅ Metrics: Accuracy, Precision, Recall, F1, AUC, Specificity
✅ Benchmark Values: 60 values parsed from results table
```

**Extraction Quality Score: 1.0 / 1.0** (Perfect)

The key intelligence here: VERA understood that "SMO" (Sequential Minimal Optimization) refers to SVM implementation, "IBk" means k-Nearest Neighbors, and parsed complex ensemble notation like "AdaBoostM1+LR" as AdaBoost with Logistic Regression base estimator. This required both pattern matching and semantic understanding, not just string searching.

### Stage 2: Intelligent Model Mapping

VERA automatically mapped each paper model to proper scikit-learn implementations. This is not trivial, as ensemble models require correct base estimator configuration:

| Paper Model | scikit-learn Implementation |
|-------------|----------------------------|
| Naive Bayes (NB) | `GaussianNB()` |
| Logistic Regression (LR) | `LogisticRegression(max_iter=1000, random_state=42)` |
| SVM (SMO) | `SVC(kernel='rbf', probability=True, random_state=42)` |
| KNN (IBk) | `KNeighborsClassifier(n_neighbors=5)` |
| Random Forest | `RandomForestClassifier(n_estimators=100, random_state=42)` |
| Decision Tree | `DecisionTreeClassifier(random_state=42)` |
| **AdaBoost + Decision Stump** | `AdaBoostClassifier(estimator=DecisionTreeClassifier(max_depth=1), n_estimators=50, random_state=42)` |
| **AdaBoost + LR** | `AdaBoostClassifier(estimator=LogisticRegression(max_iter=1000), n_estimators=50, random_state=42)` |
| **Bagging + LR** | `BaggingClassifier(estimator=LogisticRegression(max_iter=1000), n_estimators=10, random_state=42)` |
| JRip (rule learner) | `DecisionTreeClassifier(max_depth=5, random_state=42)` (approximation) |

**Every model mapped to a real, properly configured sklearn class.** The ensemble mappings are particularly impressive. VERA correctly understood that AdaBoost+DS means AdaBoost with a decision stump (depth-1 tree) as the weak learner, while AdaBoost+LR uses logistic regression. For Weka-specific models like JRip (a rule learner), VERA uses decision tree approximations. This level of semantic understanding is what enables autonomous replication.

### Stage 3: Autonomous Replication

VERA executed the complete replication pipeline:

1. Downloaded the UCI Cleveland Heart Disease dataset (297 samples, 13 features)
2. Applied standard preprocessing: median imputation for missing values, StandardScaler for feature normalization, stratified splitting to preserve class distribution
3. Configured 10-fold stratified cross-validation with fixed random seed (42)
4. Trained 10 models × 10 folds = **100 training runs**
5. Calculated 6 metrics per run (accuracy, precision, recall, F1, AUC, specificity)
6. Aggregated results across folds (mean and standard deviation)

**Total execution time: ~35 seconds.** All with fixed random seeds for perfect reproducibility; run it twice, get identical results.

### Stage 4: Results Comparison 

Now for the critical question: how closely did the replicated results match the paper? Here's the accuracy comparison for all 10 models:

| Model | Paper Acc (%) | Agent Acc (%) | Delta | Match Quality |
|-------|---------------|---------------|-------|---------------|
| **Random Forest** | 81.85 | 81.84 | **0.01** | ✅ **Perfect!** |
| AdaBoost + Decision Stump | 82.84 | 83.17 | 0.33 | ✅ Excellent |
| JRip | 74.92 | 74.34 | 0.58 | ✅ Excellent |
| Naive Bayes | 83.83 | 83.17 | 0.66 | ✅ Excellent |
| Bagging + LR | 84.49 | 83.48 | 1.01 | ✅ Excellent |
| Logistic Regression | 84.82 | 82.48 | 2.34 | ✅ Good |
| SVM | 85.15 | 81.84 | 3.31 | ✅ Good |
| AdaBoost + LR | 84.82 | 80.20 | 4.62 | ✅ Good |
| KNN | 76.90 | 82.18 | 5.29 | ⚠️ Moderate |
| Bagging + REPTree | 81.52 | 81.82 | 0.30 | ✅ Excellent |

**Average delta: 1.85%**  
**All 10 models within ±6%**

These results are remarkably close! Random Forest at 0.01% difference is essentially identical. The small differences we see are expected and scientifically understood. They stem from three main sources.

**Different implementations.** The paper used Weka, VERA uses scikit-learn, and different libraries make different algorithm choices.

**Random seed variations.** Even with fixed seeds, cross-validation fold assignments may differ slightly between implementations.

**Preprocessing differences.** Papers rarely document every detail of imputation, scaling, and encoding.

All 10 models are within ±6%, demonstrating the paper's results are highly reproducible.

### Stage 5: Automated Scoring

VERA scored itself using four independent components:

```
EQ (Extraction Quality):    1.000  ★★★★★  All information extracted perfectly
CQ (Code Quality):           1.0    ✅      Generated code executed successfully
RM (Results Match):          0.82   ★★★★☆  82% match quality (excellent)
E2E (End-to-End Success):    1.0    ✅      Complete autonomous pipeline

Overall Assessment: ✅ SUCCESSFUL REPLICATION
```

**Note**: CQ and E2E are binary scores; either the code works (1.0) or it does not (0.0). There is no partial credit for "almost working" code. The RM score of 82% reflects that most metrics are very close (Random Forest, Naive Bayes, AdaBoost+DS, Bagging+REPTree) while a few show larger expected variance (KNN, AdaBoost+LR). This is a strong result indicating the paper's claims are reproducible.

### Stage 6: Comprehensive Artifacts

VERA generated multiple artifacts providing complete transparency:

1. **COMPREHENSIVE_REPORT.html**: Interactive HTML report with embedded visualizations, sortable tables, and complete methodology documentation
2. **replication_standalone.py**: ~250 lines of clean Python code containing the entire replication logic, fully reviewable and re-runnable
3. **results.json**: Machine-readable structured data with all benchmark comparisons
4. **report.md**: Text summary of extraction, replication, and comparison results
5. **blueprint.md**: Detailed extraction blueprint showing what was detected and how
6. **log.txt**: Complete execution trace with timestamps and debug information
7. **figures/**: Publication-quality visualizations (heatmaps showing model×metric performance, delta charts highlighting differences, slopegraphs comparing paper vs. agent)

Every artifact is human-reviewable. No black boxes. No "trust the AI" handwaving. A reviewer can open the standalone Python script, see exactly how each model was configured, modify hyperparameters to test sensitivity, and re-run the entire analysis independently. This transparency is what makes automated replication trustworthy.

## Robustness Across Papers

The heart disease paper demonstrates VERA's capabilities on a well-structured example. To validate robustness across diverse paper formats, we tested on three additional papers with varying complexity and challenges. The papers varied in complexity (1-12 models per paper), dataset domains (heart disease, cardiovascular disease, breast cancer), and paper layouts (some used clean tables, others had complex multi-header formats, one had text-heavy descriptions rather than structured tables). This diversity stress-tests the adaptive NLP extraction and model mapping logic.

**Across 4 papers, VERA extracted 32 models with 100% accuracy.** Every detected model was correctly mapped to a scikit-learn implementation. All 32 models were successfully replicated, with generated code executing on the first try (100% code success rate). The average Results Match (RM) score was 82%, which is excellent given known implementation differences between papers.

### Aggregate Statistics

| Metric | Value |
|--------|-------|
| Total Papers Tested | 4 |
| Total Models Extracted | 32 |
| Extraction Accuracy | 100% |
| Code Generation Success | 100% |
| Average RM Score | 0.82 (82% match) |
| Perfect EQ Score | 4/4 papers (100%) |
| Perfect E2E Score | 4/4 papers (100%) |

**Key Achievement**: One paper (cardiovascular disease prediction) included the abbreviation "XGBRF Classifier", a non-standard term not in VERA's model registry. VERA's adaptive NLP semantically matched "XGBRF" to "XGBoost" using transformer embeddings, demonstrating the value of learned semantic understanding over hand-coded rules. With native XGBoost, LightGBM, and CatBoost integration, this paper achieved 76.5% RM score, representing a +4.5 percentage point improvement over scikit-learn approximations and demonstrating the value of using native implementations when available.

## Impact and Applications

### Immediate Benefits: Speed, Objectivity, and Accessibility

**Faster validation.** What once took weeks of expert time now takes under a minute of compute time. A graduate student can verify a paper's claims before spending months building on them.

**Objective assessment.** Human reviewers bring biases and time constraints; an automated system applies consistent evaluation criteria. The four-component scoring (EQ, CQ, RM, E2E) provides quantitative reproducibility metrics that can be tracked over time and compared across papers.

**Standardization.** The UCI-first approach helps ensure that papers using standard datasets are evaluated on canonical versions, reducing variability from dataset differences.

**Democratization.** VERA reduces the technical barriers to verification, making reproducibility more accessible to students, clinicians, and researchers from other fields.

### Transforming How Science Gets Validated

This proof-of-concept unlocks new workflows that were previously impractical.

**Conference review.** Imagine submitting a paper to NeurIPS or ICML and receiving an automated replication report alongside peer reviews. Program committees could triage submissions, prioritizing papers with high reproducibility scores.

**Journal publication.** Journals could require automated verification before publication, awarding "Verified Reproducible" badges to papers that pass. This creates incentives for authors to document experiments clearly.

**Literature review.** A researcher could bulk-verify claims across hundreds of papers in a research area, identifying which results are robust and which are questionable. This enables evidence-based literature synthesis at unprecedented scale.

**Education.** Students learning machine learning could see exactly how published papers are implemented, bridging the gap between theoretical descriptions and practical code.

### Extending to Other Scientific Domains

The reproducibility crisis is not unique to machine learning; it affects psychology, economics, medicine, and virtually every empirical science. While this proof-of-concept focuses on tabular ML benchmarks, the architecture is generalizable. The same principles (intelligent extraction, canonical dataset resolution, automated execution, transparent reporting) could potentially extend to other domains: computer vision papers with ImageNet benchmarks, NLP papers with GLUE/SuperGLUE tasks, clinical trials with standardized outcome measures, or economic forecasting models with public data sources. The key insight is that many scientific claims might be automatically verifiable if we build the right infrastructure. This project demonstrates one approach to building such infrastructure.

## Current Limitations & What is Needed

### What Works Now

Our proof-of-concept successfully handles UCI tabular datasets (Cleveland Heart Disease, Wisconsin Breast Cancer, and ~20 others), scikit-learn models (SVM, Random Forest, AdaBoost, etc.), well-formatted PDFs with extractable text and tables, binary classification benchmarks with standard metrics, and papers that document experimental details clearly.

### Current Limitations

VERA has three main constraints.

**No OCR.** Scanned papers or image-based tables fail to extract because we require machine-readable text. This rules out many older papers and preprints generated by certain PDF converters.

**No deep learning.** PyTorch and TensorFlow models are not supported yet. VERA cannot replicate papers using ResNet, BERT, or transformers.

**Limited dataset coverage.** We support ~20 UCI datasets but not Kaggle, HuggingFace, or domain-specific repositories. Papers using custom or proprietary data cannot be replicated.

**Note on boosting libraries**: XGBoost, LightGBM, and CatBoost are now natively supported when installed, eliminating the previous approximation penalty. Weka-specific models (JRip, REPTree) are still approximated using scikit-learn decision trees.

## Conclusion: Make Reproducibility the Default

Research reproducibility is a significant challenge across multiple disciplines, affecting the efficiency and reliability of scientific progress. VERA demonstrates that autonomous replication is not only feasible but practical: a system that reads research papers, understands experimental protocols, executes replications, and generates comprehensive verification reports in under a minute.

Our results across four papers validate the core approach. VERA achieved 100% extraction accuracy, 100% code generation success, and an average 82% results match score, demonstrating that tabular ML benchmarks can be automatically verified with high fidelity. VERA successfully handles diverse paper formats, model complexities, and dataset variations, from simple binary classification to complex ensemble architectures.

This proof-of-concept establishes feasibility, but the broader vision extends far beyond tabular ML. The principles we have demonstrated (intelligent extraction, canonical dataset resolution, transparent code generation, and quantitative scoring) can potentially generalize to other scientific domains. Computer vision papers with ImageNet benchmarks, NLP papers with standardized evaluation suites, and clinical trials with public data all share the same underlying structure: documented methods, standard datasets, and reported results that should be independently verifiable.

The path from proof-of-concept to widespread adoption requires engineering effort rather than fundamental research breakthroughs. Expanding dataset coverage, adding deep learning support, and integrating OCR for older papers are implementation challenges with known solutions. The key opportunity lies in integration: incorporating automated verification into existing scientific workflows as a complement to traditional peer review.

We see growing momentum toward adoption. Funding agencies increasingly emphasize reproducibility, journals are implementing data and code sharing policies, and the research community recognizes the value of systematic verification. Automated replication offers practical benefits that align with these trends: faster validation, more objective assessment, and more accessible verification. By reducing the technical barriers and time investment required for replication, tools like VERA can help make reproducibility verification a routine part of the scientific process.


---

## Try It Yourself

### Option 1: Web Interface (Recommended for Demos)

```bash
# Install dependencies
pip install -r requirements-web.txt
cd frontend && npm install && cd ..

# Start backend (terminal 1)
python -m vera web

# Start frontend (terminal 2)
cd frontend && npm run dev

# Open browser to http://localhost:5173
```

The web interface provides an intuitive dashboard to explore pre-run demos with interactive visualizations, comparison tables, and three-way validation views.

### Option 2: Command Line Interface

Set up the environment:

```bash
conda create -n vera python=3.12 -y
conda activate vera
pip install -r requirements.txt
```

Replicate the heart disease paper (~35 seconds):

```bash
# By default, VERA runs only the models tested in the paper
python -m vera --pdf test_papers/HeartDiseaseProj.pdf --output_dir demo/heart_disease --seed 42
open demo/heart_disease/article/COMPREHENSIVE_REPORT.html
```

**What you will see**: 10 models extracted from the PDF, 60 benchmark values automatically parsed, full replication with scikit-learn showing excellent agreement (82% match quality, all models within ±6%), interactive visualizations comparing paper vs. replicated performance, and reviewable standalone Python script with all replication code.

### Links & Resources

- **GitHub Repository**: Contact authors for code access
- **Interactive Demo Reports**: See `demo/` folder for 4 complete replications
- **Technical Documentation**: See repository for implementation details
- **Questions or Feedback**: andre.chu@utah.edu

We welcome collaboration, feedback, and contributions from the community. If you have papers you would like us to test, datasets to add, or model implementations to contribute, please reach out!

---

## Acknowledgments & Disclaimer

This is a research prototype and proof-of-concept demonstrating the feasibility of autonomous replication for machine learning papers. While promising, **it should complement, not replace, human review and expertise.** Automated replication is a tool for researchers, reviewers, and editors, not a substitute for critical thinking about experimental design, statistical validity, or scientific interpretation. This work was conducted as part of research into AI-assisted scientific workflows.

---

## Authors & Affiliations

**Andre Chu¹'²** and **Warren Pettine¹'²'³'⁴**

**Contributions**:
- Software design and implementation: Andre Chu
- Project supervision: Warren Pettine

**Affiliations**:
1. Medical Machine Intelligence Lab, Department of Psychiatry, University of Utah
2. Department of Biomedical Informatics, University of Utah
3. Department of Biomedical Engineering, University of Utah
4. Mountain Biometrics, Inc. (D.B.A. Medical Timeseries Networks)

**Date**: December 2025  
**Contact**: andre.chu@utah.edu