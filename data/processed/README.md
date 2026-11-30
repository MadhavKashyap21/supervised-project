# Processed Data Directory

This folder stores all **cleaned, preprocessed, and engineered data files** produced by the pipeline after operating on the raw datasets.

## Pipeline Flow

```
data/raw/            →     src/preprocessing/     →     data/processed/
cv.csv                     text_cleaner.py               cleaned_resumes.parquet
job.csv                    skill_extractor.py            cleaned_jobs.parquet
matches.csv                feature_builder.py            feature_matrix.parquet
```

---

## 📁 Expected Output Files

| Filename | Format | Produced By | Description |
|---|---|---|---|
| `cleaned_resumes.parquet` | Parquet | `src/preprocessing/` | Normalized resume records with clean text, extracted skills, education level, and years of experience |
| `cleaned_jobs.parquet` | Parquet | `src/preprocessing/` | Normalized job postings with cleaned descriptions and canonical skill lists |
| `feature_matrix.parquet` | Parquet | `src/features/feature_builder.py` | Full multimodal feature matrix (12 columns) ready for supervised training |
| `eda_summary.json` | JSON | `scripts/run_eda.py` | Key EDA statistics: class distributions, score means, missing value counts |

---

## 📋 Feature Matrix Schema (`feature_matrix.parquet`)

This is the **primary input file for the supervised machine learning model training pipeline**.

| Feature Column | Type | Source | Description |
|---|---|---|---|
| `semantic_score` | float | SBERT cosine similarity | Deep semantic alignment between resume and job description |
| `skill_score` | float | Skill coverage ratio | Fraction of job-required skills present in candidate profile |
| `position_score` | float | Title fuzzy match | Job title and candidate role alignment |
| `category_score` | float | Category match | Industry category compatibility |
| `experience_score` | float | Experience ratio | Candidate experience vs. job requirement |
| `education_score` | float | Education tier | Degree level compatibility (Ordinal mapping) |
| `raw_score` | float | Weighted aggregate | Weighted linear combination of sub-scores |
| `skill_x_semantic` | float | **Engineered** | Interaction: `skill_score × semantic_score` |
| `exp_x_edu` | float | **Engineered** | Interaction: `experience_score × education_score` |
| `composite_quality` | float | **Engineered** | Composite weighted quality score |
| `score_mean` | float | **Engineered** | Row mean of core 6 sub-scores |
| `score_std` | float | **Engineered** | Row standard deviation of core 6 sub-scores |
| **`label`** | int | Ground truth | Binary target: `1` = Good Match, `0` = Low Match |

---

## 🔧 How to Generate Processed Files

After activating your virtual environment:

```bash
# Step 1: Run EDA (outputs eda_summary.json)
python scripts/run_eda.py

# Step 2: Train the model (internally generates feature_matrix and saves model)
python -m src.models.train
```

> **Note:** Files are auto-generated the first time the training pipeline runs. 
> This folder will be empty until you run the pipeline at least once.
