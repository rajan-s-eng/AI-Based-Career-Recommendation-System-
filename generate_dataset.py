"""
generate_dataset.py
-------------------
Generates a realistic, reproducible Kaggle-schema CSV dataset for the
AI-Based Career Recommendation System (1,500 labeled candidate records
across 15 modern career paths).

Schema follows common Kaggle Career Recommendation datasets:
- Candidate_ID, Age, Education_Level, Academic_Stream, CGPA, Experience_Years
- Skills (semicolon-separated technical & soft skills)
- Interests (semicolon-separated career domains/interests)
- 10 numeric aptitude scores (1-10 scale)
- Recommended_Career (target label)
"""

from __future__ import annotations

import json
import random
from pathlib import Path

import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
METADATA_PATH = BASE_DIR / "dataset" / "career_metadata.json"
OUTPUT_CSV = BASE_DIR / "dataset" / "career_recommendation_dataset.csv"

SEED = 42
SAMPLES_PER_CAREER = 100  # 15 careers * 100 = 1,500 balanced records

# Base aptitude profile vectors (mean on 1-10 scale):
# [Python, Math_Stats, Web_Dev, Design, Security, Cloud, Data_Analysis, Communication, Leadership, Business]
APTITUDE_COLUMNS = [
    "Python_Score",
    "Math_Stats_Score",
    "Web_Dev_Score",
    "Design_Score",
    "Security_Score",
    "Cloud_Score",
    "Data_Analysis_Score",
    "Communication_Score",
    "Leadership_Score",
    "Business_Score",
]

CAREER_PROFILES = {
    "AI / ML Engineer": {
        "aptitude": [9.0, 9.0, 4.5, 3.8, 4.5, 6.2, 8.2, 5.8, 5.0, 4.8],
        "streams": ["Computer Science", "Data Science", "Electronics", "Mathematics"],
        "stream_probs": [0.45, 0.30, 0.12, 0.13],
        "edu": ["Bachelor's", "Master's", "PhD"],
        "edu_probs": [0.45, 0.43, 0.12],
        "cgpa_mean": 8.4,
    },
    "Data Scientist": {
        "aptitude": [8.4, 9.2, 3.8, 4.2, 3.5, 5.0, 9.3, 6.8, 5.5, 6.5],
        "streams": ["Data Science", "Mathematics", "Computer Science", "Economics"],
        "stream_probs": [0.35, 0.30, 0.25, 0.10],
        "edu": ["Bachelor's", "Master's", "PhD"],
        "edu_probs": [0.42, 0.46, 0.12],
        "cgpa_mean": 8.3,
    },
    "Software Developer": {
        "aptitude": [8.2, 7.0, 6.5, 4.0, 5.5, 6.2, 6.0, 6.2, 5.4, 4.8],
        "streams": ["Computer Science", "Information Technology", "Electronics"],
        "stream_probs": [0.60, 0.30, 0.10],
        "edu": ["Bachelor's", "Master's", "Diploma"],
        "edu_probs": [0.72, 0.23, 0.05],
        "cgpa_mean": 7.9,
    },
    "Full-Stack Web Developer": {
        "aptitude": [6.8, 5.5, 9.3, 7.3, 5.0, 6.5, 5.0, 6.5, 5.2, 5.2],
        "streams": ["Computer Science", "Information Technology", "Design"],
        "stream_probs": [0.55, 0.37, 0.08],
        "edu": ["Bachelor's", "Master's", "Diploma"],
        "edu_probs": [0.70, 0.18, 0.12],
        "cgpa_mean": 7.6,
    },
    "Cybersecurity Analyst": {
        "aptitude": [7.2, 6.0, 4.8, 3.0, 9.4, 7.3, 6.0, 6.2, 5.6, 4.6],
        "streams": ["Information Technology", "Computer Science", "Electronics"],
        "stream_probs": [0.45, 0.42, 0.13],
        "edu": ["Bachelor's", "Master's", "Diploma"],
        "edu_probs": [0.68, 0.24, 0.08],
        "cgpa_mean": 7.8,
    },
    "Cloud & DevOps Engineer": {
        "aptitude": [7.5, 6.0, 5.5, 3.2, 7.3, 9.4, 6.2, 6.3, 6.0, 5.0],
        "streams": ["Information Technology", "Computer Science", "Electronics"],
        "stream_probs": [0.42, 0.45, 0.13],
        "edu": ["Bachelor's", "Master's", "Diploma"],
        "edu_probs": [0.68, 0.26, 0.06],
        "cgpa_mean": 7.8,
    },
    "Mobile App Developer": {
        "aptitude": [6.2, 5.2, 7.6, 7.8, 4.5, 5.4, 4.8, 6.3, 5.0, 5.0],
        "streams": ["Computer Science", "Information Technology", "Design"],
        "stream_probs": [0.52, 0.38, 0.10],
        "edu": ["Bachelor's", "Master's", "Diploma"],
        "edu_probs": [0.72, 0.16, 0.12],
        "cgpa_mean": 7.5,
    },
    "UX / UI Designer": {
        "aptitude": [3.5, 4.0, 6.4, 9.5, 2.8, 3.0, 5.0, 8.2, 6.2, 6.2],
        "streams": ["Design", "Computer Science", "Arts & Media", "Psychology"],
        "stream_probs": [0.55, 0.15, 0.18, 0.12],
        "edu": ["Bachelor's", "Master's", "Diploma"],
        "edu_probs": [0.65, 0.23, 0.12],
        "cgpa_mean": 7.7,
    },
    "Product Manager": {
        "aptitude": [4.5, 6.0, 5.0, 6.6, 3.5, 4.5, 7.4, 9.2, 9.2, 9.0],
        "streams": ["Business", "Computer Science", "Engineering", "Economics"],
        "stream_probs": [0.40, 0.28, 0.17, 0.15],
        "edu": ["Bachelor's", "Master's", "MBA"],
        "edu_probs": [0.38, 0.24, 0.38],
        "cgpa_mean": 8.1,
    },
    "Business Intelligence Analyst": {
        "aptitude": [5.8, 7.2, 3.8, 5.2, 3.2, 4.2, 9.1, 7.6, 6.2, 8.2],
        "streams": ["Business", "Data Science", "Commerce", "Economics"],
        "stream_probs": [0.32, 0.25, 0.23, 0.20],
        "edu": ["Bachelor's", "Master's", "MBA"],
        "edu_probs": [0.60, 0.25, 0.15],
        "cgpa_mean": 7.8,
    },
    "Data Engineer": {
        "aptitude": [8.4, 7.2, 4.8, 3.2, 5.6, 8.5, 8.6, 5.6, 5.2, 5.0],
        "streams": ["Computer Science", "Data Science", "Information Technology"],
        "stream_probs": [0.42, 0.35, 0.23],
        "edu": ["Bachelor's", "Master's", "Diploma"],
        "edu_probs": [0.62, 0.34, 0.04],
        "cgpa_mean": 8.1,
    },
    "Robotics & Embedded Engineer": {
        "aptitude": [7.8, 8.0, 3.5, 4.4, 4.8, 4.5, 5.6, 5.5, 5.0, 4.0],
        "streams": ["Electronics", "Mechanical", "Computer Science"],
        "stream_probs": [0.50, 0.32, 0.18],
        "edu": ["Bachelor's", "Master's", "PhD"],
        "edu_probs": [0.58, 0.35, 0.07],
        "cgpa_mean": 8.0,
    },
    "Digital Marketing Specialist": {
        "aptitude": [3.0, 4.8, 5.6, 7.5, 2.5, 3.2, 6.8, 9.1, 7.4, 8.8],
        "streams": ["Business", "Arts & Media", "Commerce", "Psychology"],
        "stream_probs": [0.36, 0.32, 0.20, 0.12],
        "edu": ["Bachelor's", "Master's", "Diploma"],
        "edu_probs": [0.68, 0.22, 0.10],
        "cgpa_mean": 7.4,
    },
    "Financial Analyst": {
        "aptitude": [4.8, 8.6, 2.8, 3.2, 3.5, 3.0, 8.4, 7.5, 6.8, 9.3],
        "streams": ["Commerce", "Economics", "Business", "Mathematics"],
        "stream_probs": [0.35, 0.30, 0.22, 0.13],
        "edu": ["Bachelor's", "Master's", "MBA"],
        "edu_probs": [0.50, 0.22, 0.28],
        "cgpa_mean": 8.2,
    },
    "Healthcare Informatics Specialist": {
        "aptitude": [6.0, 7.2, 3.8, 4.5, 5.8, 4.8, 8.5, 7.8, 6.4, 6.4],
        "streams": ["Healthcare & Bio", "Data Science", "Information Technology", "Computer Science"],
        "stream_probs": [0.46, 0.24, 0.18, 0.12],
        "edu": ["Bachelor's", "Master's", "PhD"],
        "edu_probs": [0.48, 0.44, 0.08],
        "cgpa_mean": 8.1,
    },
}

EXTRA_SKILLS_POOL = [
    "Communication", "Git", "Problem Solving", "Teamwork", "Excel", "SQL",
    "Python", "Agile", "Data Visualization", "Time Management", "Presentation",
    "Linux", "Cloud Security", "Project Management",
]

EXTRA_INTERESTS_POOL = [
    "Technology", "Problem Solving", "Analytics", "Research", "Leadership",
    "Creativity", "Business", "Automation", "Strategy", "Innovation",
]


def build_dataset() -> pd.DataFrame:
    rng = np.random.default_rng(SEED)
    random.seed(SEED)

    with open(METADATA_PATH, "r", encoding="utf-8") as f:
        metadata = json.load(f)

    rows = []
    candidate_num = 1

    for career, profile in CAREER_PROFILES.items():
        meta = metadata[career]
        core_skills = meta["core_skills"]
        core_interests = meta["interests"]
        apt_means = np.array(profile["aptitude"], dtype=float)

        for _ in range(SAMPLES_PER_CAREER):
            # Sample 3 to 5 core skills + 2 to 3 realistic cross-domain skills
            n_core = random.randint(3, min(5, len(core_skills)))
            chosen_skills = random.sample(core_skills, n_core)
            cross_pool = [s for s in EXTRA_SKILLS_POOL if s not in chosen_skills]
            chosen_skills += random.sample(cross_pool, random.randint(2, 3))
            # Occasionally include an overlapping skill from a related career
            if random.random() < 0.45:
                other_career = random.choice([c for c in CAREER_PROFILES.keys() if c != career])
                adj_skills = [s for s in metadata[other_career]["core_skills"] if s not in chosen_skills]
                if adj_skills:
                    chosen_skills += random.sample(adj_skills, min(random.randint(1, 2), len(adj_skills)))
            random.shuffle(chosen_skills)

            # Sample 1 to 3 core interests + 1 to 2 cross-domain interests
            n_int = random.randint(1, min(3, len(core_interests)))
            chosen_interests = random.sample(core_interests, n_int)
            if random.random() < 0.75:
                extra_int = [i for i in EXTRA_INTERESTS_POOL if i not in chosen_interests]
                chosen_interests += random.sample(extra_int, min(random.randint(1, 2), len(extra_int)))
            random.shuffle(chosen_interests)

            education = rng.choice(profile["edu"], p=profile["edu_probs"])
            stream = rng.choice(profile["streams"], p=profile["stream_probs"])

            if education in ("PhD", "MBA"):
                age = int(rng.integers(24, 34))
                exp_years = round(float(np.clip(rng.normal(4.2, 2.0), 0.5, 10.0)), 1)
            elif education == "Master's":
                age = int(rng.integers(22, 31))
                exp_years = round(float(np.clip(rng.normal(2.5, 1.8), 0.0, 8.0)), 1)
            else:
                age = int(rng.integers(19, 28))
                exp_years = round(float(np.clip(rng.normal(1.4, 1.4), 0.0, 6.0)), 1)

            cgpa = round(float(np.clip(rng.normal(profile["cgpa_mean"], 0.68), 5.8, 9.9)), 2)

            # Aptitude scores with realistic variance (std=1.85 so adjacent roles overlap naturally)
            apt_scores = np.clip(np.round(rng.normal(apt_means, 1.85), 1), 1.0, 10.0)

            row = {
                "Candidate_ID": f"CND-{candidate_num:04d}",
                "Age": age,
                "Education_Level": education,
                "Academic_Stream": stream,
                "CGPA": cgpa,
                "Experience_Years": exp_years,
                "Skills": "; ".join(chosen_skills),
                "Interests": "; ".join(chosen_interests),
            }
            for col, val in zip(APTITUDE_COLUMNS, apt_scores):
                row[col] = float(val)
            row["Recommended_Career"] = career

            rows.append(row)
            candidate_num += 1

    df = pd.DataFrame(rows)
    df = df.sample(frac=1.0, random_state=SEED).reset_index(drop=True)
    # Reassign clean sequential Candidate_IDs after shuffle
    df["Candidate_ID"] = [f"CND-{i:04d}" for i in range(1, len(df) + 1)]
    return df


def main() -> None:
    df = build_dataset()
    OUTPUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUTPUT_CSV, index=False, encoding="utf-8")
    print(f"Saved dataset: {OUTPUT_CSV} ({len(df)} rows, {len(df.columns)} columns)")
    print(f"Target classes: {df['Recommended_Career'].nunique()}")
    print(df["Recommended_Career"].value_counts().to_string())


if __name__ == "__main__":
    main()

