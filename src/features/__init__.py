"""
Features Package: Embedding generation, lexical & set-based similarity metrics,
and composite feature engineering.
"""
from .similarity_metrics import (
    calculate_jaccard_similarity,
    calculate_overlap_coefficient,
    calculate_skill_coverage,
    calculate_experience_match,
    calculate_education_match,
    cosine_similarity_score
)
from .embeddings import get_text_embedding, compute_semantic_similarity
from .feature_builder import build_feature_vector

__all__ = [
    "calculate_jaccard_similarity",
    "calculate_overlap_coefficient",
    "calculate_skill_coverage",
    "calculate_experience_match",
    "calculate_education_match",
    "cosine_similarity_score",
    "get_text_embedding",
    "compute_semantic_similarity",
    "build_feature_vector"
]
