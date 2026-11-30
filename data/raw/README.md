# Raw Data Directory

This folder stores the **original, untouched source datasets** for the Multimodal Resume–Job Matching and Skill Gap Analysis System.

## ⚠️ Important Notice
**Do NOT modify, overwrite, or delete the files in this directory.**
All data transformations and preprocessing are applied to output copies in `data/processed/`.

---

## 📁 Expected Files

| Filename | Size | Rows | Description |
|---|---|---|---|
| `cv.csv` | ~185 MB | — | Candidate resume profiles with parsed skills, experience, and education fields |
| `job.csv` | ~33 MB | 45,121 | Job postings with descriptions, clean skill lists, education and experience requirements |
| `matches.csv` | ~20 MB | 122,562 | Ground-truth labeled candidate-job pairing records with sub-scores and final compatibility labels |

---

## 📋 Column Reference

### `cv.csv` — Candidate Resume Data
| Column | Type | Description |
|---|---|---|
| `candidate_id` | str | Unique candidate identifier (e.g., `cand_00001`) |
| `skills` / `clean_skills` | str/json | Extracted technical and soft skills from the resume |
| `job_title_history` | str | Most recent or target job title(s) |
| `education_text` | str | Education background description |
| `experience_years` | float | Total years of professional experience |
| `summary_text` / `cv_text` | str | Full resume text or professional summary |
| `embedding` | str/list | Pre-computed dense embedding vector (if available) |

### `job.csv` — Job Postings Data
| Column | Type | Description |
|---|---|---|
| `job_id` | int | Unique job listing identifier |
| `job_title` | str | Official title of the job posting |
| `category` | str | Industry/domain category (e.g., FINANCE, IT, ENGINEERING) |
| `job_description` | str | Full raw job description text |
| `job_text` | str | Cleaned/processed version of job description |
| `clean_skills` | str | Comma-separated extracted skill entities |
| `clean_skills_json` | json | JSON list of skill objects |
| `education_text` | str | Education requirement (e.g., "Bachelor's in Computer Science") |
| `years_required` | float | Minimum years of experience required |
| `embedding` | str/list | Pre-computed dense embedding vector (if available) |

### `matches.csv` — Ground-Truth Match Labels
| Column | Type | Description |
|---|---|---|
| `candidate_id` | str | Reference to `cv.csv` candidate identifier |
| `job_id` | int | Reference to `job.csv` job identifier |
| `final_score` | float | Overall compatibility score (0.0 to 1.0) |
| `raw_score` | float | Unweighted aggregate sub-score |
| `label_strength` | str | Match quality label: `strong_positive`, `medium_positive`, `weak_positive`, `negative` |
| `semantic_score` | float | SBERT cosine similarity between resume and JD |
| `skill_score` | float | Skill set overlap / coverage ratio |
| `position_score` | float | Job title/role alignment score |
| `category_score` | float | Industry category match score |
| `experience_score` | float | Experience years alignment score |
| `education_score` | float | Education tier compatibility score |
| `candidate_rank` | int | Rank of this job for the candidate |
| `candidate_rank_pct` | float | Percentile rank (1.0 = best match for candidate) |

---

## 📌 Data Location Note
Your dataset files (`cv.csv`, `job.csv`, `matches.csv`) are currently located in the **project root** directory:
```
C:\Users\fa373\Desktop\supervised project\
```
The `src/config.py` loader automatically resolves file locations — it checks the **project root first**, then `data/raw/`.
You may optionally move the files here for cleaner organization.
