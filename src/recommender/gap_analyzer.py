"""
Skill Gap Analyzer: Evaluates skill alignment, identifies missing technical
and soft skills, and calculates coverage metrics.
"""
from typing import Set, List, Dict, Any


def analyze_skill_gap(
    candidate_skills: List[str],
    job_skills: List[str]
) -> Dict[str, Any]:
    """
    Performs comprehensive set-based gap analysis between candidate skills
    and employer job requirements.
    """
    cand_set: Set[str] = {s.lower().strip() for s in candidate_skills if s}
    job_set: Set[str] = {s.lower().strip() for s in job_skills if s}

    matched = sorted(list(cand_set.intersection(job_set)))
    missing = sorted(list(job_set.difference(cand_set)))
    additional = sorted(list(cand_set.difference(job_set)))

    total_req = len(job_set)
    matched_count = len(matched)
    missing_count = len(missing)

    coverage_pct = round((matched_count / total_req * 100), 1) if total_req > 0 else 100.0

    # Categorize readiness
    if coverage_pct >= 80:
        readiness_status = "Job-Ready (High Compatibility)"
        readiness_color = "green"
    elif coverage_pct >= 50:
        readiness_status = "Upskilling Recommended (Moderate Compatibility)"
        readiness_color = "orange"
    else:
        readiness_status = "Substantial Skill Gaps (Foundation Required)"
        readiness_color = "red"

    return {
        "matched_skills": matched,
        "missing_skills": missing,
        "additional_skills": additional,
        "total_required_skills": total_req,
        "matched_count": matched_count,
        "missing_count": missing_count,
        "coverage_percentage": coverage_pct,
        "readiness_status": readiness_status,
        "readiness_color": readiness_color
    }
