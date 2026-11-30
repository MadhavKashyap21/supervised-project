"""
Similarity Metrics: Jaccard, Overlap, Skill Coverage, Cosine Similarity,
and Experience/Education alignment functions.
"""
from typing import Set, Sequence
import numpy as np


def calculate_jaccard_similarity(set_a: Set[str], set_b: Set[str]) -> float:
    """Computes Jaccard Similarity: |A ∩ B| / |A ∪ B|."""
    if not set_a or not set_b:
        return 0.0
    intersection = len(set_a.intersection(set_b))
    union = len(set_a.union(set_b))
    return float(intersection / union) if union > 0 else 0.0


def calculate_overlap_coefficient(set_a: Set[str], set_b: Set[str]) -> float:
    """Computes Szymkiewicz-Simpson Overlap: |A ∩ B| / min(|A|, |B|)."""
    if not set_a or not set_b:
        return 0.0
    intersection = len(set_a.intersection(set_b))
    min_len = min(len(set_a), len(set_b))
    return float(intersection / min_len) if min_len > 0 else 0.0


def calculate_skill_coverage(candidate_skills: Set[str], job_skills: Set[str]) -> float:
    """
    Computes Job Skill Coverage: |Candidate ∩ Job| / |Job|
    Indicates what fraction of the employer's required skills the candidate possesses.
    """
    if not job_skills:
        return 1.0  # If job requires 0 explicit skills, candidate satisfies 100%
    matched = len(candidate_skills.intersection(job_skills))
    return float(matched / len(job_skills))


def cosine_similarity_score(vec_a: np.ndarray, vec_b: np.ndarray) -> float:
    """Computes Cosine Similarity between two 1-D or 2-D vectors."""
    a = np.asarray(vec_a).ravel()
    b = np.asarray(vec_b).ravel()
    norm_a = np.linalg.norm(a)
    norm_b = np.linalg.norm(b)
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    dot = np.dot(a, b)
    score = float(dot / (norm_a * norm_b))
    return float(np.clip(score, 0.0, 1.0))


def calculate_experience_match(cand_years: float, req_years: float) -> float:
    """
    Calculates experience alignment score between 0.0 and 1.0.
    1.0 if candidate has >= req_years, linearly scaled down otherwise.
    """
    if req_years <= 0:
        return 1.0
    ratio = cand_years / req_years
    return float(min(1.0, max(0.0, ratio)))


def calculate_education_match(cand_edu: str, req_edu: str) -> float:
    """
    Ordinal comparison of education levels:
    PhD (4) > Master's (3) > Bachelor's (2) > Associate (1) > High School (0)
    """
    tier_map = {
        "high school": 0,
        "diploma": 1,
        "associate": 1,
        "bachelor's": 2,
        "bachelor": 2,
        "master's": 3,
        "master": 3,
        "phd": 4,
        "doctorate": 4
    }

    c_tier = tier_map.get(str(cand_edu).lower(), 2)
    r_tier = tier_map.get(str(req_edu).lower(), 2)

    if c_tier >= r_tier:
        return 1.0
    return float(max(0.2, c_tier / max(1, r_tier)))
