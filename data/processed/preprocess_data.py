"""
Data Preprocessing Script: Cleans raw CSVs, extracts skills,
and writes normalized Parquet files to data/processed/.

Usage:
    python data/processed/preprocess_data.py

Outputs:
    data/processed/cleaned_jobs.parquet
    data/processed/cleaned_resumes.parquet
    data/processed/feature_matrix.parquet
    data/processed/eda_summary.json
"""
import sys
import json
import logging
from pathlib import Path

# Project root on path
ROOT_DIR = Path(__file__).resolve().parent.parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import pandas as pd
import numpy as np
from src.config import (
    JOB_DATA_PATH,
    MATCHES_DATA_PATH,
    PROCESSED_DATA_DIR,
    ALL_FEATURES,
    POSITIVE_LABELS
)
from src.preprocessing.text_cleaner import clean_text
from src.features.feature_builder import enrich_feature_dataframe

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")


def preprocess_jobs(nrows: int = None) -> pd.DataFrame:
    logging.info("Preprocessing job postings...")
    df = pd.read_csv(JOB_DATA_PATH, nrows=nrows)
    df["clean_text_normalized"] = df["job_description"].fillna(df.get("job_text", "")).apply(
        lambda x: clean_text(str(x))
    )
    df["years_required"] = pd.to_numeric(df.get("years_required", 0), errors="coerce").fillna(0.0)
    df.to_parquet(PROCESSED_DATA_DIR / "cleaned_jobs.parquet", index=False)
    logging.info(f"Saved cleaned_jobs.parquet ({len(df):,} rows)")
    return df


def build_feature_matrix(nrows: int = None) -> pd.DataFrame:
    logging.info("Building supervised feature matrix from matches...")
    df = pd.read_csv(MATCHES_DATA_PATH, nrows=nrows)

    # Binary target label
    if "label_strength" in df.columns:
        df["label"] = df["label_strength"].str.lower().isin(POSITIVE_LABELS).astype(int)
    elif "final_score" in df.columns:
        df["label"] = (df["final_score"] >= 0.50).astype(int)
    else:
        raise ValueError("Cannot find 'label_strength' or 'final_score' in matches dataset.")

    feature_df = enrich_feature_dataframe(df)
    feature_df["label"] = df["label"].values

    out_path = PROCESSED_DATA_DIR / "feature_matrix.parquet"
    feature_df.to_parquet(out_path, index=False)
    logging.info(f"Saved feature_matrix.parquet ({len(feature_df):,} rows, {len(feature_df.columns)} columns)")

    # EDA summary
    score_cols = [c for c in ALL_FEATURES if c in feature_df.columns]
    summary = {
        "total_pairs": int(len(feature_df)),
        "positive_matches": int(feature_df["label"].sum()),
        "negative_matches": int((feature_df["label"] == 0).sum()),
        "class_balance_pct": {
            "positive": round(float(feature_df["label"].mean() * 100), 2),
            "negative": round(float((1 - feature_df["label"].mean()) * 100), 2)
        },
        "feature_statistics": feature_df[score_cols].describe().round(4).to_dict()
    }

    with open(PROCESSED_DATA_DIR / "eda_summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    logging.info("Saved eda_summary.json")

    return feature_df


if __name__ == "__main__":
    logging.info("Starting data preprocessing pipeline...")
    preprocess_jobs()
    build_feature_matrix()
    logging.info("All processed files written to data/processed/")
