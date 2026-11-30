"""Profile the supplied CSVs and train a candidate-grouped label proxy model.

The target labels in matches.csv are generated from an existing heuristic score;
this model therefore predicts that dataset label, not real-world hiring success.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    log_loss,
)
from sklearn.model_selection import GroupShuffleSplit
import joblib


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT
ARTIFACTS = ROOT / "artifacts"
EDA = ARTIFACTS / "eda"
FEATURES = [
    "semantic_score", "skill_score", "position_score", "category_score",
    "experience_score", "education_score",
]
LABELS = ["weak_positive", "medium_positive", "strong_positive"]


def read_data() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    cv = pd.read_csv(DATA / "cv.csv", usecols=[
        "candidate_id", "years_experience", "inferred_category", "clean_skills",
        "resume_text", "education_text", "experience_text",
    ], low_memory=False)
    jobs = pd.read_csv(DATA / "job.csv", usecols=[
        "job_id", "category", "job_title", "years_required", "clean_skills",
        "job_description", "education_text",
    ], low_memory=False)
    matches = pd.read_csv(DATA / "matches.csv", usecols=[
        "candidate_id", "job_id", "label_strength", "final_score", "raw_score",
        *FEATURES, "candidate_rank", "candidate_rank_pct",
    ], low_memory=False)
    return cv, jobs, matches


def profile(frame: pd.DataFrame) -> dict:
    numeric = frame.select_dtypes(include="number")
    return {
        "rows": int(len(frame)),
        "columns": int(len(frame.columns)),
        "column_names": frame.columns.tolist(),
        "missing_cells": int(frame.isna().sum().sum()),
        "missing_pct_by_column": (frame.isna().mean().mul(100).round(3)).to_dict(),
        "duplicate_rows": int(frame.duplicated().sum()),
        "numeric_summary": numeric.describe().round(4).to_dict(),
    }


def make_eda(cv: pd.DataFrame, jobs: pd.DataFrame, matches: pd.DataFrame) -> dict:
    EDA.mkdir(parents=True, exist_ok=True)
    reports = {"cv.csv": profile(cv), "job.csv": profile(jobs), "matches.csv": profile(matches)}
    reports["joins"] = {
        "candidate_ids_in_matches_not_cv": int((~matches.candidate_id.isin(cv.candidate_id)).sum()),
        "job_ids_in_matches_not_job_file": int((~matches.job_id.isin(jobs.job_id)).sum()),
        "unique_candidates_in_matches": int(matches.candidate_id.nunique()),
        "unique_jobs_in_matches": int(matches.job_id.nunique()),
        "duplicate_candidate_job_pairs": int(matches.duplicated(["candidate_id", "job_id"]).sum()),
    }
    reports["labels"] = matches.label_strength.value_counts(dropna=False).to_dict()
    reports["label_pct"] = matches.label_strength.value_counts(normalize=True, dropna=False).mul(100).round(3).to_dict()
    reports["target_score_ranges"] = matches.groupby("label_strength", observed=False).final_score.agg(
        ["count", "min", "median", "max", "mean"]
    ).round(4).to_dict(orient="index")
    reports["warnings"] = [
        "label_strength is a heuristic label derived from scoring logic, not an observed hiring outcome.",
        "final_score, raw_score, candidate_rank, and candidate_rank_pct are excluded from model features to reduce target leakage.",
        "The feature scores are themselves components of the upstream matching heuristic; model metrics measure proxy-label reproduction only.",
        "The strong_positive class is rare; inspect per-class recall and macro F1 instead of accuracy alone.",
    ]
    (EDA / "eda_report.json").write_text(json.dumps(reports, indent=2, default=str), encoding="utf-8")
    pd.DataFrame({"label_strength": matches.label_strength.value_counts().index,
                  "count": matches.label_strength.value_counts().values}).to_csv(EDA / "label_counts.csv", index=False)
    corr = matches[FEATURES + ["final_score", "raw_score", "candidate_rank_pct"]].corr(numeric_only=True)
    corr.to_csv(EDA / "score_correlations.csv")

    label_lines = "\n".join(
        f"| {label} | {count:,} | {reports['label_pct'][label]:.2f}% |"
        for label, count in matches.label_strength.value_counts().items()
    )
    mean_lines = "\n".join(
        f"| {name} | {value:.3f} |"
        for name, value in matches[FEATURES].mean().items()
    )
    summary = f"""# EDA summary — resume–job matching data

## Dataset profile

| File | Rows | Columns | Missing cells | Exact duplicate rows |
|---|---:|---:|---:|---:|
| cv.csv | {len(cv):,} | {len(cv.columns)} | {int(cv.isna().sum().sum()):,} | {int(cv.duplicated().sum()):,} |
| job.csv | {len(jobs):,} | {len(jobs.columns)} | {int(jobs.isna().sum().sum()):,} | {int(jobs.duplicated().sum()):,} |
| matches.csv | {len(matches):,} | {len(matches.columns)} | {int(matches.isna().sum().sum()):,} | {int(matches.duplicated().sum()):,} |

The match file contains **{matches.candidate_id.nunique():,} unique candidates** and **{matches.job_id.nunique():,} unique jobs**. Candidate/job pair duplicates: **{reports['joins']['duplicate_candidate_job_pairs']:,}**. Missing candidate or job join keys: **{reports['joins']['candidate_ids_in_matches_not_cv'] + reports['joins']['job_ids_in_matches_not_job_file']:,}**.

## Supplied label distribution

| Label | Pairs | Share |
|---|---:|---:|
{label_lines}

The `strong_positive` class is rare compared with medium and weak positives. The training report therefore includes per-class performance and macro F1.

## Mean component scores

| Feature | Mean |
|---|---:|
{mean_lines}

## Interpretation

`label_strength` and `final_score` are generated by the upstream scoring heuristic. This dataset does not provide recruiter judgments, interviews, offers, or hires. Consequently, model results measure reproduction of the source labels and must not be interpreted as real-world hiring validity. The training model excludes `final_score`, `raw_score`, `candidate_rank`, and `candidate_rank_pct`; it uses only the six component scores. Those component scores still originate from the upstream heuristic.

See `eda_overview.png`, `score_correlations.csv`, and `../label_proxy_metrics.json` for the detailed plots and evaluation results.
"""
    (EDA / "EDA_SUMMARY.md").write_text(summary, encoding="utf-8")

    sns.set_theme(style="whitegrid")
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    order = [label for label in LABELS if label in matches.label_strength.unique()]
    counts = matches.label_strength.value_counts().reindex(order)
    sns.barplot(x=counts.index, y=counts.values, ax=axes[0], color="#2563eb")
    axes[0].set(title="Label distribution", xlabel="Provided heuristic label", ylabel="Pair count")
    axes[0].tick_params(axis="x", rotation=18)
    sns.heatmap(corr.loc[FEATURES + ["final_score", "raw_score"], FEATURES + ["final_score", "raw_score"]],
                annot=True, fmt=".2f", cmap="vlag", center=0, ax=axes[1])
    axes[1].set_title("Score-feature correlation")
    fig.tight_layout()
    fig.savefig(EDA / "eda_overview.png", dpi=160, bbox_inches="tight")
    plt.close(fig)
    return reports


def train(matches: pd.DataFrame) -> dict:
    clean = matches.dropna(subset=["candidate_id", "label_strength"]).copy()
    clean = clean[clean.label_strength.isin(LABELS)].copy()
    X = clean[FEATURES].apply(pd.to_numeric, errors="coerce").fillna(0.0)
    y = clean.label_strength.astype(str)
    splitter = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
    train_idx, test_idx = next(splitter.split(X, y, groups=clean.candidate_id))
    X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
    y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]
    model = RandomForestClassifier(
        n_estimators=350, max_depth=16, min_samples_leaf=2,
        class_weight="balanced_subsample", random_state=42, n_jobs=-1,
    )
    model.fit(X_train, y_train)
    pred = model.predict(X_test)
    prob = model.predict_proba(X_test)
    class_order = model.classes_.tolist()
    metrics = {
        "model": "RandomForestClassifier",
        "target": "label_strength",
        "target_interpretation": "heuristic label proxy; not an observed hiring outcome",
        "features": FEATURES,
        "excluded_leakage_fields": ["final_score", "raw_score", "candidate_rank", "candidate_rank_pct"],
        "split": "GroupShuffleSplit by candidate_id (80/20)",
        "random_state": 42,
        "train_rows": int(len(train_idx)), "test_rows": int(len(test_idx)),
        "train_candidates": int(clean.iloc[train_idx].candidate_id.nunique()),
        "test_candidates": int(clean.iloc[test_idx].candidate_id.nunique()),
        "candidate_overlap": int(len(set(clean.iloc[train_idx].candidate_id) & set(clean.iloc[test_idx].candidate_id))),
        "class_order": class_order,
        "test_class_counts": y_test.value_counts().to_dict(),
        "accuracy": float(accuracy_score(y_test, pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_test, pred)),
        "macro_f1": float(f1_score(y_test, pred, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y_test, pred, average="weighted", zero_division=0)),
        "log_loss": float(log_loss(y_test, prob, labels=class_order)),
        "classification_report": classification_report(y_test, pred, labels=class_order, output_dict=True, zero_division=0),
        "confusion_matrix": confusion_matrix(y_test, pred, labels=class_order).tolist(),
        "feature_importance": dict(sorted(zip(FEATURES, map(float, model.feature_importances_)), key=lambda x: x[1], reverse=True)),
    }
    ARTIFACTS.mkdir(exist_ok=True)
    joblib.dump({"model": model, "features": FEATURES, "classes": class_order, "target": "label_strength"},
                ARTIFACTS / "label_proxy_model.joblib")
    (ARTIFACTS / "label_proxy_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    cm = pd.DataFrame(metrics["confusion_matrix"], index=class_order, columns=class_order)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=axes[0])
    axes[0].set(title="Candidate-held-out confusion matrix", xlabel="Predicted", ylabel="Actual")
    fi = pd.Series(metrics["feature_importance"]).sort_values()
    fi.plot.barh(ax=axes[1], color="#0f766e")
    axes[1].set(title="Random forest feature importance", xlabel="Importance")
    fig.tight_layout()
    fig.savefig(EDA / "model_evaluation.png", dpi=160, bbox_inches="tight")
    plt.close(fig)
    return metrics


def main() -> None:
    cv, jobs, matches = read_data()
    reports = make_eda(cv, jobs, matches)
    metrics = train(matches)
    summary = {
        "cv_rows": reports["cv.csv"]["rows"], "job_rows": reports["job.csv"]["rows"],
        "match_rows": reports["matches.csv"]["rows"], "labels": reports["labels"],
        "candidate_overlap": metrics["candidate_overlap"], "accuracy": metrics["accuracy"],
        "macro_f1": metrics["macro_f1"], "metrics_file": str(ARTIFACTS / "label_proxy_metrics.json"),
        "model_file": str(ARTIFACTS / "label_proxy_model.joblib"),
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
