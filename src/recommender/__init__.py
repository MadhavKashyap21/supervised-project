"""
Recommender Package: Skill gap analysis and personalized learning course engine.
"""
from .gap_analyzer import analyze_skill_gap
from .course_engine import CourseRecommendationEngine

__all__ = [
    "analyze_skill_gap",
    "CourseRecommendationEngine"
]
