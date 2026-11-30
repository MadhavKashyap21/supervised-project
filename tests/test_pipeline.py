"""
Unit & Integration Tests for Resume-Job Matching and Skill Gap Pipeline.
"""
import unittest
from src.preprocessing.text_cleaner import clean_text
from src.preprocessing.skill_extractor import SkillExtractor
from src.features.similarity_metrics import (
    calculate_jaccard_similarity,
    calculate_skill_coverage,
    calculate_experience_match,
    calculate_education_match
)
from src.recommender.gap_analyzer import analyze_skill_gap
from src.recommender.course_engine import CourseRecommendationEngine


class TestResumeMatchingPipeline(unittest.TestCase):

    def setUp(self):
        self.extractor = SkillExtractor()
        self.recommender = CourseRecommendationEngine()

    def test_text_cleaning(self):
        raw = "Contact: test@gmail.com, Phone: 123-456-7890. Experienced in Python & C++ development! Visit https://example.com"
        cleaned = clean_text(raw)
        self.assertNotIn("test@gmail.com", cleaned)
        self.assertNotIn("https", cleaned)
        self.assertIn("c++", cleaned)
        self.assertIn("python", cleaned)

    def test_skill_extraction(self):
        text = "Candidate is proficient in Python, Docker, Kubernetes, React, and SQL with great communication."
        skills = self.extractor.extract_skills(text)
        self.assertIn("python", skills["technical"])
        self.assertIn("docker", skills["technical"])
        self.assertIn("kubernetes", skills["technical"])
        self.assertIn("communication", skills["soft"])

    def test_gap_analysis(self):
        cand_skills = ["python", "sql", "pandas", "git"]
        job_skills = ["python", "docker", "kubernetes", "sql", "aws"]
        gap = analyze_skill_gap(cand_skills, job_skills)
        self.assertEqual(sorted(gap["matched_skills"]), ["python", "sql"])
        self.assertEqual(sorted(gap["missing_skills"]), ["aws", "docker", "kubernetes"])
        self.assertEqual(gap["coverage_percentage"], 40.0)

    def test_course_recommendations(self):
        rec = self.recommender.recommend_for_skill("docker")
        self.assertTrue(len(rec["courses"]) > 0)
        self.assertTrue(len(rec["certifications"]) > 0)

    def test_experience_matching(self):
        self.assertEqual(calculate_experience_match(5.0, 3.0), 1.0)
        self.assertEqual(calculate_experience_match(2.0, 4.0), 0.5)


if __name__ == "__main__":
    unittest.main()
