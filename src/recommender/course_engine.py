"""
Course & Certification Recommendation Engine:
Maps missing skills to high-yield online courses, certifications, and learning pathways.
"""
import json
import urllib.parse
from pathlib import Path
from typing import List, Dict, Any
from src.config import RESOURCES_PATH


class CourseRecommendationEngine:
    def __init__(self, resources_path: Path = RESOURCES_PATH):
        self.resources: Dict[str, Any] = {}
        self._load_resources(resources_path)

    def _load_resources(self, resources_path: Path):
        if resources_path.exists():
            with open(resources_path, "r", encoding="utf-8") as f:
                self.resources = json.load(f)

    def recommend_for_skill(self, skill: str) -> Dict[str, Any]:
        """
        Retrieves curated courses, certifications, and links for an individual skill.
        Generates dynamic fallback recommendations if not explicitly in taxonomy.
        """
        s_clean = skill.lower().strip()
        encoded = urllib.parse.quote_plus(skill)

        if s_clean in self.resources:
            info = self.resources[s_clean]
            courses = info.get("courses", [])
            certs = info.get("certifications", [])
            category = info.get("category", "Technology")
        else:
            courses = [
                {
                    "name": f"Mastering {skill.title()}: Complete Masterclass",
                    "platform": "Coursera Search",
                    "url": f"https://www.coursera.org/search?query={encoded}",
                    "level": "Intermediate",
                    "hours": "20h"
                },
                {
                    "name": f"{skill.title()} From Scratch: Practical Hands-On",
                    "platform": "Udemy Search",
                    "url": f"https://www.udemy.com/courses/search/?q={encoded}",
                    "level": "Beginner to Intermediate",
                    "hours": "15h"
                }
            ]
            certs = [f"Industry Certified {skill.title()} Practitioner"]
            category = "Technical Proficiency"

        return {
            "skill": skill.title(),
            "category": category,
            "courses": courses,
            "certifications": certs
        }

    def generate_learning_roadmap(self, missing_skills: List[str]) -> List[Dict[str, Any]]:
        """
        Generates a structured, prioritized learning roadmap for all missing skills.
        """
        roadmap = []
        for skill in missing_skills:
            rec = self.recommend_for_skill(skill)
            roadmap.append(rec)
        return roadmap
