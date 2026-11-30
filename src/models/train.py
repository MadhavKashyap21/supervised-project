"""Canonical entry point for the candidate-grouped heuristic-label model."""
from __future__ import annotations

import json
from pathlib import Path

import joblib

ROOT = Path(__file__).resolve().parents[2]


def train_supervised_matching_model(max_samples: int | None = None):
    """Run EDA and train the current label-proxy model.

    ``max_samples`` is retained for source compatibility. The canonical training
    workflow always uses the complete labeled file so its held-out evaluation is
    reproducible and sufficiently representative.
    """
    if max_samples is not None:
        raise ValueError("Partial training is disabled; run the full dataset build instead.")
    from scripts.build_data_model import make_eda, read_data, train

    cv, jobs, matches = read_data()
    make_eda(cv, jobs, matches)
    metrics = train(matches)
    artifact = joblib.load(ROOT / "artifacts" / "label_proxy_model.joblib")
    return artifact["model"], None, metrics


if __name__ == "__main__":
    _, _, result = train_supervised_matching_model()
    print(json.dumps({
        "accuracy": result["accuracy"],
        "balanced_accuracy": result["balanced_accuracy"],
        "macro_f1": result["macro_f1"],
        "candidate_overlap": result["candidate_overlap"],
    }, indent=2))
