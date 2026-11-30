"""
Feature Builder: Assembles multimodal features (semantic, skill overlap,
experience, education, and polynomial interaction terms) for training and inference.
"""
import numpy as np
import pandas as pd
from typing import Dict, Any, List
from src.config import BASE_FEATURES, ENGINEERED_FEATURES, ALL_FEATURES


def enrich_feature_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """
    Enriches a dataframe containing the 7 base matching scores
    with high-signal interaction and statistical features.
    """
    out = df.copy()

    # Ensure all base features exist with default 0.0
    for col in BASE_FEATURES:
        if col not in out.columns:
            out[col] = 0.0
        out[col] = out[col].fillna(0.0).astype(float)

    # Engineered interaction features
    out["skill_x_semantic"] = out["skill_score"] * out["semantic_score"]
    out["exp_x_edu"] = out["experience_score"] * out["education_score"]
    out["composite_quality"] = (
        0.35 * out["semantic_score"] +
        0.30 * out["skill_score"] +
        0.15 * out["position_score"] +
        0.10 * out["experience_score"] +
        0.10 * out["education_score"]
    )

    score_cols = [
        "semantic_score", "skill_score", "position_score",
        "category_score", "experience_score", "education_score"
    ]
    out["score_mean"] = out[score_cols].mean(axis=1)
    out["score_std"] = out[score_cols].std(axis=1).fillna(0.0)

    return out[ALL_FEATURES]


def build_feature_vector(feature_dict: Dict[str, float]) -> np.ndarray:
    """
    Constructs a 1 x D feature vector suitable for model prediction
    from a single evaluation dictionary.
    """
    df = pd.DataFrame([feature_dict])
    enriched = enrich_feature_dataframe(df)
    return enriched.values
