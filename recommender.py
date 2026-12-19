"""
recommender.py
--------------
Hybrid AI Career Recommendation engine combining:
  1. Trained scikit-learn ML classifier probability scores
  2. Transparent Skill-Overlap & Skill-Gap Analysis against career metadata
  3. Personalized career roadmaps, certifications, demand, and salary outlook
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

import joblib
import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "career_model.joblib"
METADATA_PATH = BASE_DIR / "dataset" / "career_metadata.json"
METRICS_PATH = BASE_DIR / "models" / "model_metrics.json"
DATA_PATH = BASE_DIR / "dataset" / "career_recommendation_dataset.csv"

APTITUDE_FIELDS = [
    ("Python_Score", "Python & Coding"),
    ("Math_Stats_Score", "Math & Statistics"),
    ("Web_Dev_Score", "Web Development"),
    ("Design_Score", "UI/UX & Design"),
    ("Security_Score", "Security"),
    ("Cloud_Score", "Cloud & DevOps"),
    ("Data_Analysis_Score", "Data Analysis"),
    ("Communication_Score", "Communication"),
    ("Leadership_Score", "Leadership"),
    ("Business_Score", "Business Strategy"),
]


class CareerRecommender:
    def __init__(self) -> None:
        self.artifact = joblib.load(MODEL_PATH)
        self.pipeline = self.artifact["pipeline"]
        self.model_name = self.artifact["model_name"]
        self.classes: List[str] = list(self.artifact["classes"])
        self.numeric_cols: List[str] = list(self.artifact["numeric_cols"])
        self.categorical_cols: List[str] = list(self.artifact["categorical_cols"])

        with open(METADATA_PATH, "r", encoding="utf-8") as f:
            self.metadata: Dict[str, Dict[str, Any]] = json.load(f)

        with open(METRICS_PATH, "r", encoding="utf-8") as f:
            self.metrics: Dict[str, Any] = json.load(f)

    def get_options(self) -> Dict[str, List[str]]:
        skills = set()
        interests = set()
        for meta in self.metadata.values():
            skills.update(meta.get("core_skills", []))
            interests.update(meta.get("interests", []))
        skills.update(["Git", "Excel", "Agile", "Teamwork", "Project Management", "Presentation"])
        interests.update(["Innovation", "Technology", "Research", "Analytics", "Leadership"])
        return {
            "skills": sorted(skills),
            "interests": sorted(interests),
            "education_levels": ["Diploma", "Bachelor's", "Master's", "MBA", "PhD"],
            "academic_streams": self.metrics["dataset_summary"]["academic_streams"],
        }

    def recommend(self, profile: Dict[str, Any], top_k: int = 5) -> Dict[str, Any]:
        """Generate Top-K explainable career recommendations for a candidate profile."""
        raw_skills = profile.get("skills", [])
        if isinstance(raw_skills, str):
            raw_skills = [s.strip() for s in raw_skills.replace(";", ",").split(",") if s.strip()]
        user_skills = [s.strip() for s in raw_skills if s.strip()]
        user_skills_lower = {s.lower() for s in user_skills}

        raw_interests = profile.get("interests", [])
        if isinstance(raw_interests, str):
            raw_interests = [i.strip() for i in raw_interests.replace(";", ",").split(",") if i.strip()]
        user_interests = [i.strip() for i in raw_interests if i.strip()]
        user_interests_lower = {i.lower() for i in user_interests}

        row: Dict[str, Any] = {
            "Age": float(np.clip(float(profile.get("age", 22)), 16, 65)),
            "CGPA": float(np.clip(float(profile.get("cgpa", 7.8)), 4.0, 10.0)),
            "Experience_Years": float(np.clip(float(profile.get("experience_years", 1.0)), 0.0, 35.0)),
            "Education_Level": str(profile.get("education_level", "Bachelor's")),
            "Academic_Stream": str(profile.get("academic_stream", "Computer Science")),
        }

        aptitude_map = {}
        for col, label in APTITUDE_FIELDS:
            val = float(np.clip(float(profile.get(col, profile.get(col.lower(), 5.0))), 1.0, 10.0))
            row[col] = val
            aptitude_map[label] = val

        skills_text = " ".join(user_skills)
        interests_text = " ".join(user_interests)
        row["Combined_Text"] = f"{skills_text} {interests_text}".lower()

        df_input = pd.DataFrame([row])
        ml_probs = self.pipeline.predict_proba(df_input)[0]

        scored_careers = []
        for idx, career in enumerate(self.classes):
            meta = self.metadata[career]
            core_skills = meta["core_skills"]
            core_interests = meta["interests"]

            matched_skills = [s for s in core_skills if s.lower() in user_skills_lower]
            missing_skills = [s for s in core_skills if s.lower() not in user_skills_lower]
            matched_interests = [i for i in core_interests if i.lower() in user_interests_lower]

            skill_coverage = len(matched_skills) / max(len(core_skills), 1)
            interest_coverage = len(matched_interests) / max(len(core_interests), 1)
            ml_score = float(ml_probs[idx])

            # Weighted hybrid score for transparent, grounded ranking
            # ML probability drives primary ranking; skill & interest alignment enrich tie-breaking
            hybrid_score = 0.72 * ml_score + 0.20 * skill_coverage + 0.08 * interest_coverage

            scored_careers.append(
                {
                    "career": career,
                    "domain": meta["domain"],
                    "summary": meta["summary"],
                    "ml_probability": round(ml_score * 100, 1),
                    "skill_match_pct": round(skill_coverage * 100, 1),
                    "interest_match_pct": round(interest_coverage * 100, 1),
                    "hybrid_score": round(hybrid_score * 100, 1),
                    "demand": meta["demand"],
                    "growth_outlook": meta["growth_outlook"],
                    "salary_range_inr": meta["salary_range_inr"],
                    "salary_range_usd": meta["salary_range_usd"],
                    "matched_skills": matched_skills,
                    "missing_skills": missing_skills,
                    "matched_interests": matched_interests,
                    "roadmap": meta["roadmap"],
                    "certifications": meta["certifications"],
                    "accent": meta["accent"],
                }
            )

        scored_careers.sort(key=lambda item: (item["ml_probability"], item["hybrid_score"]), reverse=True)

        # Top 3 strongest aptitude traits for user insight
        top_strengths = sorted(aptitude_map.items(), key=lambda kv: kv[1], reverse=True)[:3]

        return {
            "model_used": self.model_name,
            "model_test_accuracy": round(self.metrics["best_metrics"]["test_accuracy"] * 100, 2),
            "profile_summary": {
                "education_level": row["Education_Level"],
                "academic_stream": row["Academic_Stream"],
                "cgpa": round(row["CGPA"], 2),
                "experience_years": round(row["Experience_Years"], 1),
                "skill_count": len(user_skills),
                "interest_count": len(user_interests),
                "top_strengths": [{"trait": k, "score": v} for k, v in top_strengths],
            },
            "recommendations": scored_careers[:top_k],
        }

