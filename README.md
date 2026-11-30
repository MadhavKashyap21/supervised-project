# Multimodal Resume–Job Matching and Skill Gap Analysis System
### Using Supervised Machine Learning and Natural Language Processing (NLP)

---

## 📌 Project Overview
This project explores resume–job matching with **Natural Language Processing (NLP)** and **Supervised Machine Learning**. Its supplied match labels are heuristic outputs rather than observed recruiter or hiring decisions.

The system extracts structured entities (skills, experience, education, certifications), calculates lexical and semantic similarities, and predicts the supplied heuristic match labels. The Streamlit dashboard provides match analysis, EDA, and model evaluation. Model metrics must be interpreted as heuristic-label reproduction, not candidate suitability validation.

---

## 🚀 Key Modules & Capabilities
1. **Intelligent Text Preprocessing & Entity Extraction (`src/preprocessing/`)**:
   - Boundary-safe regex and taxonomy matching across 5,000+ technical and soft skills.
   - Robust resume parsing supporting `.pdf`, `.docx`, and `.txt` files.
   - Text normalization, domain-aware stop-word removal, and lemmatization.

2. **Multimodal Feature Engineering (`src/features/`)**:
   - **Semantic Embeddings**: Sentence-BERT (`all-MiniLM-L6-v2`) dense vector embeddings (384-d) with cosine similarity.
   - **Skill Metrics**: Jaccard similarity, Szymkiewicz-Simpson overlap coefficient, and job requirement coverage ratio.
   - **Experience & Education Alignment**: Ordinal degree matching and linear experience thresholds.
   - **Interaction Terms**: Polynomial and composite features (`skill_x_semantic`, `exp_x_edu`, `composite_quality`).

3. **Supervised Matching Model (`src/models/`)**:
   - Reproducible Random Forest label-proxy model trained on the supplied labeled candidate-job pairs.
   - Candidate-grouped holdout metrics, with direct score/rank leakage fields excluded.
   - Serialized model and evaluation artifacts under `artifacts/`.

4. **Skill Gap & Recommendation Engine (`src/recommender/`)**:
   - Set-theoretic gap differencing: Computes Matched Skills vs. Missing Critical Skills.
   - Knowledge base mapping missing competencies to top courses (Coursera, Udemy, edX) and certifications (AWS, GCP, CKA, PMP).

5. **Interactive Web Application (`app/`)**:
   - Streamlit dashboard with real-time score gauges, multi-criteria radar charts, skill badge visualizers, and learning roadmap cards.

---

## 📂 Project Architecture

```plaintext
supervised-project/
│
├── data/                                # Centralized data & taxonomies
│   ├── raw/                             # Original untouched datasets (cv.csv, job.csv, matches.csv)
│   └── taxonomy/                        # Skill dictionaries & ontology
│       ├── technical_skills.json        # 5,000+ technical skills & aliases
│       ├── soft_skills.json             # Soft skills taxonomy
│       └── learning_resources.json      # Curated courses, platforms, & certs
│
├── src/                                 # Core Source Code
│   ├── config.py                        # Centralized paths, hyperparameters & constants
│   ├── preprocessing/                   # NLP Cleaning & Entity Extraction
│   │   ├── text_cleaner.py              # Text normalizer & lemmatizer
│   │   ├── resume_parser.py             # PDF/DOCX/TXT resume extractor
│   │   └── skill_extractor.py           # Boundary-safe taxonomy matcher
│   ├── features/                        # Multimodal Feature Engineering
│   │   ├── embeddings.py                # SBERT / TF-IDF semantic embeddings
│   │   ├── similarity_metrics.py        # Jaccard, Overlap, Coverage, Cosine
│   │   └── feature_builder.py           # Feature matrices & interaction terms
│   ├── models/                          # Supervised Machine Learning
│   │   ├── train.py                     # XGBoost training pipeline
│   │   └── evaluate.py                  # Accuracy, ROC-AUC, F1, Confusion Matrix
│   └── recommender/                     # Gap Analysis & Learning Recommendations
│       ├── gap_analyzer.py              # Matched vs. Missing skill calculator
│       └── course_engine.py             # Maps missing skills to courses & certs
│
├── artifacts/                           # Saved models & evaluation benchmarks
│   ├── metrics_report.json              # Benchmark evaluation results (>92% Acc)
│   └── feature_names.json               # Trained feature schema
│
├── app/                                 # Streamlit Web Application
│   ├── app.py                           # Main dashboard application
│   └── components/                      # Reusable UI widgets & Plotly charts
│       ├── ui_cards.py                  # HTML/CSS badges & cards
│       └── charts.py                    # Animated gauge & radar charts
│
├── scripts/                             # Utility scripts
│   └── run_eda.py                       # Automated Exploratory Data Analysis
├── tests/                               # Verification & unit tests
│   └── test_pipeline.py                 # Pipeline test suite
├── requirements.txt                     # Dependencies
└── README.md                            # Documentation
```

---

## ⚙️ Quickstart & Execution Guide

### 1. Activate Environment
```powershell
# From project root:
.\venv\Scripts\Activate.ps1
```

### 2. Run Pipeline Tests
```bash
python -m unittest tests/test_pipeline.py
```

### 3. Run EDA and train the label-proxy model
```bash
python scripts/build_data_model.py
```

### 4. Launch the EDA and model dashboard
```bash
streamlit run app/data_eda_dashboard.py
```

---

## Performance interpretation

Earlier example benchmark figures are not measured results for this project. See the current metrics file after running the build script.

## Current CSV analysis and reproducible model

The build script reads `cv.csv`, `job.csv`, and `matches.csv` from the project root, creates the human-readable EDA report and plots under `artifacts/eda/`, and trains `artifacts/label_proxy_model.joblib`. It writes the actual held-out metrics to `artifacts/label_proxy_metrics.json`.

```powershell
python scripts/build_data_model.py
streamlit run app/data_eda_dashboard.py
```

The model predicts the supplied `label_strength` classes using the six component scores. The labels are generated by the source scoring heuristic and are not observed hiring outcomes. `final_score`, `raw_score`, and candidate ranking fields are excluded as direct leakage fields. Evaluation holds out whole candidates, but still measures reproduction of the heuristic labels, not suitability for real hiring decisions. Review per-class metrics and the rare `strong_positive` class before interpreting aggregate scores.
