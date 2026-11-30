"""
Configuration module for Multimodal Resume-Job Matching and Skill Gap Analysis System.
Centralizes all paths, hyperparameters, model constants, and feature specifications.
"""
from pathlib import Path
import os

# Base directory (supervised project root)
BASE_DIR = Path(__file__).resolve().parent.parent

# Data directories
DATA_DIR = BASE_DIR / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
TAXONOMY_DIR = DATA_DIR / "taxonomy"
ARTIFACTS_DIR = BASE_DIR / "artifacts"
NOTEBOOKS_DIR = BASE_DIR / "notebooks"

# Ensure directories exist
for folder in [DATA_DIR, RAW_DATA_DIR, PROCESSED_DATA_DIR, TAXONOMY_DIR, ARTIFACTS_DIR, NOTEBOOKS_DIR]:
    folder.mkdir(parents=True, exist_ok=True)

# Dataset file locations (checks project root first, then data/raw/)
def resolve_data_path(filename: str) -> Path:
    root_file = BASE_DIR / filename
    if root_file.exists():
        return root_file
    raw_file = RAW_DATA_DIR / filename
    return raw_file

CV_DATA_PATH = resolve_data_path("cv.csv")
JOB_DATA_PATH = resolve_data_path("job.csv")
MATCHES_DATA_PATH = resolve_data_path("matches.csv")

# Taxonomy files
TECH_SKILLS_PATH = TAXONOMY_DIR / "technical_skills.json"
SOFT_SKILLS_PATH = TAXONOMY_DIR / "soft_skills.json"
RESOURCES_PATH = TAXONOMY_DIR / "learning_resources.json"

# Serialized Model Artifacts
MODEL_PATH = ARTIFACTS_DIR / "xgb_matching_model.joblib"
SCALER_PATH = ARTIFACTS_DIR / "scaler.joblib"
METRICS_PATH = ARTIFACTS_DIR / "metrics_report.json"
FEATURE_NAMES_PATH = ARTIFACTS_DIR / "feature_names.json"

# NLP & Embedding Settings
SBERT_MODEL_NAME = "all-MiniLM-L6-v2"
EMBEDDING_DIM = 384
MAX_SEQ_LENGTH = 256

# Feature Columns used for Supervised ML Model
BASE_FEATURES = [
    "semantic_score",
    "skill_score",
    "position_score",
    "category_score",
    "experience_score",
    "education_score",
    "raw_score"
]

ENGINEERED_FEATURES = [
    "skill_x_semantic",
    "exp_x_edu",
    "composite_quality",
    "score_mean",
    "score_std"
]

ALL_FEATURES = BASE_FEATURES + ENGINEERED_FEATURES

# Target Label Configuration
MATCH_SCORE_THRESHOLD = 0.50
POSITIVE_LABELS = ["strong_positive", "medium_positive"]

# Supervised Model Hyperparameters (XGBoost)
RANDOM_STATE = 42
TEST_SIZE = 0.20
XGB_PARAMS = {
    "n_estimators": 250,
    "max_depth": 5,
    "learning_rate": 0.05,
    "subsample": 0.85,
    "colsample_bytree": 0.85,
    "random_state": RANDOM_STATE,
    "eval_metric": "logloss",
    "n_jobs": -1
}
