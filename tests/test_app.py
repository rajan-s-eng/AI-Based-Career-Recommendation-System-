"""
tests/test_app.py
-----------------
Automated test suite for CareerLens AI (AI-Based Career Recommendation System).
Verifies dataset integrity, ML model artifact, hybrid recommendation engine,
and Flask REST API routes.
"""

from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

import pandas as pd

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

from app import app
from recommender import DATA_PATH, METADATA_PATH, METRICS_PATH, MODEL_PATH, CareerRecommender


class TestCareerRecommendationSystem(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.client = app.test_client()
        cls.recommender = CareerRecommender()

    def test_dataset_exists_and_valid(self) -> None:
        self.assertTrue(DATA_PATH.exists(), "Dataset CSV missing")
        df = pd.read_csv(DATA_PATH)
        self.assertEqual(len(df), 1500)
        self.assertEqual(df["Recommended_Career"].nunique(), 15)
        self.assertEqual(int(df.isna().sum().sum()), 0)
        required_cols = {
            "Candidate_ID",
            "Age",
            "Education_Level",
            "Academic_Stream",
            "CGPA",
            "Experience_Years",
            "Skills",
            "Interests",
            "Recommended_Career",
        }
        self.assertTrue(required_cols.issubset(set(df.columns)))

    def test_artifacts_exist(self) -> None:
        self.assertTrue(MODEL_PATH.exists(), "Trained model artifact missing")
        self.assertTrue(METRICS_PATH.exists(), "Model metrics JSON missing")
        self.assertTrue(METADATA_PATH.exists(), "Career metadata JSON missing")
        with open(METRICS_PATH, "r", encoding="utf-8") as f:
            metrics = json.load(f)
        self.assertGreaterEqual(metrics["best_metrics"]["test_accuracy"], 0.85)

    def test_recommender_ai_profile(self) -> None:
        profile = {
            "age": 22,
            "cgpa": 9.0,
            "education_level": "Master's",
            "academic_stream": "Computer Science",
            "experience_years": 1.0,
            "skills": ["Python", "Machine Learning", "Deep Learning", "PyTorch", "TensorFlow", "SQL", "Statistics"],
            "interests": ["Artificial Intelligence", "Research", "Problem Solving"],
            "Python_Score": 9.5,
            "Math_Stats_Score": 9.2,
            "Web_Dev_Score": 4.0,
            "Design_Score": 3.0,
            "Security_Score": 4.0,
            "Cloud_Score": 6.0,
            "Data_Analysis_Score": 8.5,
            "Communication_Score": 6.0,
            "Leadership_Score": 5.0,
            "Business_Score": 4.5,
        }
        res = self.recommender.recommend(profile, top_k=5)
        self.assertEqual(len(res["recommendations"]), 5)
        top = res["recommendations"][0]
        self.assertEqual(top["career"], "AI / ML Engineer")
        self.assertGreater(top["ml_probability"], 50.0)
        self.assertIn("Python", top["matched_skills"])

    def test_recommender_ux_profile(self) -> None:
        profile = {
            "age": 23,
            "cgpa": 8.1,
            "education_level": "Bachelor's",
            "academic_stream": "Design",
            "experience_years": 1.5,
            "skills": ["Figma", "User Research", "Wireframing", "Prototyping", "Design Systems", "Accessibility"],
            "interests": ["Design", "Creativity", "Psychology"],
            "Python_Score": 2.5,
            "Math_Stats_Score": 3.5,
            "Web_Dev_Score": 6.0,
            "Design_Score": 9.8,
            "Security_Score": 2.0,
            "Cloud_Score": 2.5,
            "Data_Analysis_Score": 4.5,
            "Communication_Score": 8.8,
            "Leadership_Score": 6.0,
            "Business_Score": 6.0,
        }
        res = self.recommender.recommend(profile, top_k=5)
        self.assertEqual(res["recommendations"][0]["career"], "UX / UI Designer")

    def test_flask_routes(self) -> None:
        r_home = self.client.get("/")
        self.assertEqual(r_home.status_code, 200)
        self.assertIn(b"CareerLens AI", r_home.data)

        r_health = self.client.get("/api/health")
        self.assertEqual(r_health.status_code, 200)
        self.assertEqual(r_health.get_json()["status"], "healthy")

        r_careers = self.client.get("/api/careers")
        self.assertEqual(r_careers.status_code, 200)
        self.assertEqual(r_careers.get_json()["count"], 15)

        r_metrics = self.client.get("/api/metrics")
        self.assertEqual(r_metrics.status_code, 200)
        self.assertIn("model_comparison", r_metrics.get_json())

        r_ds = self.client.get("/api/dataset-sample?page=1&page_size=10")
        self.assertEqual(r_ds.status_code, 200)
        self.assertEqual(len(r_ds.get_json()["rows"]), 10)

    def test_recommend_endpoint_json(self) -> None:
        resp = self.client.post(
            "/recommend",
            json={
                "age": 24,
                "cgpa": 8.3,
                "education_level": "Master's",
                "academic_stream": "Information Technology",
                "experience_years": 2.5,
                "skills": ["Network Security", "Linux", "Ethical Hacking", "SIEM", "Cryptography"],
                "interests": ["Cybersecurity", "Forensics"],
                "Security_Score": 9.5,
                "Cloud_Score": 7.5,
                "Python_Score": 7.2,
                "top_k": 5,
            },
        )
        self.assertEqual(resp.status_code, 200)
        data = resp.get_json()
        self.assertEqual(data["status"], "ok")
        self.assertEqual(data["recommendations"][0]["career"], "Cybersecurity Analyst")


if __name__ == "__main__":
    unittest.main(verbosity=2)

