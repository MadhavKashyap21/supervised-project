"""
Skill Extractor: Extracts technical and soft skills from text using
taxonomy mapping, canonical aliases, and boundary-safe regex patterns.
"""
import json
import re
from pathlib import Path
from typing import Set, List, Dict
from src.config import TECH_SKILLS_PATH, SOFT_SKILLS_PATH


class SkillExtractor:
    def __init__(self, tech_path: Path = TECH_SKILLS_PATH, soft_path: Path = SOFT_SKILLS_PATH):
        self.tech_skills: Set[str] = set()
        self.soft_skills: Set[str] = set()
        self.aliases: Dict[str, str] = {}
        self._load_taxonomies(tech_path, soft_path)

    def _load_taxonomies(self, tech_path: Path, soft_path: Path):
        # Load Technical Skills
        if tech_path.exists():
            with open(tech_path, "r", encoding="utf-8") as f:
                data = json.load(f)
                for category, skills in data.items():
                    if category == "aliases":
                        self.aliases.update(skills)
                    elif isinstance(skills, list):
                        self.tech_skills.update([s.lower() for s in skills])

        # Load Soft Skills
        if soft_path.exists():
            with open(soft_path, "r", encoding="utf-8") as f:
                data = json.load(f)
                for category, skills in data.items():
                    if category == "aliases":
                        self.aliases.update(skills)
                    elif isinstance(skills, list):
                        self.soft_skills.update([s.lower() for s in skills])

    def canonicalize(self, skill: str) -> str:
        """Maps aliases to standard canonical skill names."""
        s = skill.lower().strip()
        return self.aliases.get(s, s)

    def extract_skills(self, text: str) -> Dict[str, List[str]]:
        """
        Extracts technical and soft skills from the input text.
        Returns a dictionary with 'technical', 'soft', and 'all' extracted skills.
        """
        if not isinstance(text, str) or not text.strip():
            return {"technical": [], "soft": [], "all": []}

        lower_text = " " + text.lower() + " "
        found_tech = set()
        found_soft = set()

        # Check technical skills with boundary safety
        for skill in self.tech_skills:
            # Special regex handling for skills containing symbols like c++, c#, .net
            escaped = re.escape(skill)
            pattern = rf"(?<![a-zA-Z0-9]){escaped}(?![a-zA-Z0-9])"
            if re.search(pattern, lower_text):
                found_tech.add(self.canonicalize(skill))

        # Check soft skills
        for skill in self.soft_skills:
            escaped = re.escape(skill)
            pattern = rf"(?<![a-zA-Z0-9]){escaped}(?![a-zA-Z0-9])"
            if re.search(pattern, lower_text):
                found_soft.add(self.canonicalize(skill))

        tech_list = sorted(list(found_tech))
        soft_list = sorted(list(found_soft))
        all_list = sorted(list(found_tech.union(found_soft)))

        return {
            "technical": tech_list,
            "soft": soft_list,
            "all": all_list
        }
