"""
Automated Exploratory Data Analysis (EDA) Script.
Generates descriptive statistics, distribution checks, and correlation summaries.
"""
import sys
from pathlib import Path

# Add project root to path
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import pandas as pd
import numpy as np
from src.config import MATCHES_DATA_PATH, JOB_DATA_PATH, CV_DATA_PATH


def run_comprehensive_eda():
    print("=" * 60)
    print("  EXPLORATORY DATA ANALYSIS: RESUME-JOB MATCHING SYSTEM")
    print("=" * 60)

    # 1. Matches Dataset
    if MATCHES_DATA_PATH.exists():
        print(f"\n[1] Labeled Pairs Dataset ({MATCHES_DATA_PATH.name}):")
        df_matches = pd.read_csv(MATCHES_DATA_PATH, nrows=10000)
        print(f"  • Preview Loaded: {len(df_matches):,} rows | {len(df_matches.columns)} columns")
        print(f"  • Columns: {list(df_matches.columns)}")
        print("\n  Sub-score Statistical Summary:")
        score_cols = ["final_score", "semantic_score", "skill_score", "position_score", "experience_score", "education_score"]
        existing_cols = [c for c in score_cols if c in df_matches.columns]
        print(df_matches[existing_cols].describe().round(3).to_string())

        if "label_strength" in df_matches.columns:
            print("\n  Target Class Distribution ('label_strength'):")
            print(df_matches["label_strength"].value_counts(normalize=True).mul(100).round(2).to_string())
    else:
        print(f"[!] Warning: {MATCHES_DATA_PATH} not found.")

    # 2. Job Postings Dataset
    if JOB_DATA_PATH.exists():
        print(f"\n[2] Job Postings Dataset ({JOB_DATA_PATH.name}):")
        df_jobs = pd.read_csv(JOB_DATA_PATH, nrows=5000)
        print(f"  • Preview Loaded: {len(df_jobs):,} rows | {len(df_jobs.columns)} columns")
        print(f"  • Columns: {list(df_jobs.columns)}")
        if "category" in df_jobs.columns:
            print("\n  Top Job Categories:")
            print(df_jobs["category"].value_counts().head(5).to_string())
    else:
        print(f"[!] Warning: {JOB_DATA_PATH} not found.")

    print("\n" + "=" * 60)
    print("  EDA Summary Completed Successfully.")
    print("=" * 60)


if __name__ == "__main__":
    run_comprehensive_eda()
