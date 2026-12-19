"""
app.py
------
Flask web application for the AI-Based Career Recommendation System
(CareerLens AI). Serves both the interactive web interface and RESTful JSON API.

Routes:
  GET  /                    -> Main interactive dashboard
  POST /recommend           -> Top-5 ML career recommendations + skill-gap analysis
  GET  /api/health          -> Health check and model info
  GET  /api/options         -> Available skills, interests, streams, and education levels
  GET  /api/careers         -> Complete directory of all 15 careers with metadata
  GET  /api/metrics         -> Model benchmark metrics, CV stats, and EDA chart metadata
  GET  /api/dataset-sample  -> Paginated preview of the CSV dataset
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Dict

import pandas as pd
from flask import Flask, jsonify, render_template, request

from recommender import APTITUDE_FIELDS, DATA_PATH, CareerRecommender

BASE_DIR = Path(__file__).resolve().parent

app = Flask(__name__)
app.config["JSON_SORT_KEYS"] = False

recommender = CareerRecommender()
dataset_df = pd.read_csv(DATA_PATH)

SAMPLE_PERSONAS: Dict[str, Dict[str, Any]] = {
    "ai_researcher": {
        "label": "AI & Data Enthusiast",
        "age": 22,
        "education_level": "Bachelor's",
        "academic_stream": "Computer Science",
        "cgpa": 8.9,
        "experience_years": 1.0,
        "skills": ["Python", "Machine Learning", "Deep Learning", "SQL", "Statistics", "PyTorch", "Pandas"],
        "interests": ["Artificial Intelligence", "Data Science", "Research", "Problem Solving"],
        "Python_Score": 9.2,
        "Math_Stats_Score": 9.0,
        "Web_Dev_Score": 4.2,
        "Design_Score": 3.5,
        "Security_Score": 4.0,
        "Cloud_Score": 6.0,
        "Data_Analysis_Score": 8.8,
        "Communication_Score": 6.2,
        "Leadership_Score": 5.5,
        "Business_Score": 5.0,
    },
    "ux_creative": {
        "label": "Creative UX Designer",
        "age": 23,
        "education_level": "Bachelor's",
        "academic_stream": "Design",
        "cgpa": 8.2,
        "experience_years": 1.5,
        "skills": ["Figma", "User Research", "Wireframing", "Prototyping", "Design Systems", "Accessibility", "HTML/CSS"],
        "interests": ["Design", "Creativity", "Psychology", "Product Building"],
        "Python_Score": 3.0,
        "Math_Stats_Score": 4.0,
        "Web_Dev_Score": 6.5,
        "Design_Score": 9.6,
        "Security_Score": 2.5,
        "Cloud_Score": 2.8,
        "Data_Analysis_Score": 5.0,
        "Communication_Score": 8.5,
        "Leadership_Score": 6.4,
        "Business_Score": 6.2,
    },
    "cyber_defender": {
        "label": "Security Specialist",
        "age": 24,
        "education_level": "Master's",
        "academic_stream": "Information Technology",
        "cgpa": 8.3,
        "experience_years": 2.5,
        "skills": ["Network Security", "Linux", "Ethical Hacking", "SIEM", "Cryptography", "Python", "Cloud Security"],
        "interests": ["Cybersecurity", "Forensics", "Networking", "Problem Solving"],
        "Python_Score": 7.5,
        "Math_Stats_Score": 6.2,
        "Web_Dev_Score": 4.8,
        "Design_Score": 3.0,
        "Security_Score": 9.5,
        "Cloud_Score": 7.8,
        "Data_Analysis_Score": 6.0,
        "Communication_Score": 6.5,
        "Leadership_Score": 5.8,
        "Business_Score": 4.8,
    },
    "product_leader": {
        "label": "Business & Product Lead",
        "age": 26,
        "education_level": "MBA",
        "academic_stream": "Business",
        "cgpa": 8.5,
        "experience_years": 4.0,
        "skills": ["Product Strategy", "Agile", "Data Analysis", "Communication", "Roadmapping", "SQL", "Stakeholder Management"],
        "interests": ["Leadership", "Business", "Product Building", "Strategy"],
        "Python_Score": 4.2,
        "Math_Stats_Score": 6.4,
        "Web_Dev_Score": 4.5,
        "Design_Score": 6.5,
        "Security_Score": 3.2,
        "Cloud_Score": 4.0,
        "Data_Analysis_Score": 7.8,
        "Communication_Score": 9.4,
        "Leadership_Score": 9.3,
        "Business_Score": 9.2,
    },
}


@app.route("/")
def index():
    options = recommender.get_options()
    metrics = recommender.metrics
    return render_template(
        "index.html",
        options=options,
        aptitude_fields=APTITUDE_FIELDS,
        personas=SAMPLE_PERSONAS,
        metrics=metrics,
    )


@app.route("/recommend", methods=["POST"])
def recommend():
    payload = request.get_json(silent=True)
    if payload is None:
        payload = request.form.to_dict(flat=True)
        payload["skills"] = request.form.getlist("skills") or payload.get("skills", "")
        payload["interests"] = request.form.getlist("interests") or payload.get("interests", "")

    try:
        top_k = int(payload.get("top_k", 5))
        top_k = max(1, min(top_k, 10))
        result = recommender.recommend(payload, top_k=top_k)
        return jsonify({"status": "ok", **result})
    except (ValueError, TypeError) as exc:
        return jsonify({"status": "error", "message": f"Invalid profile input: {exc}"}), 400


@app.route("/api/health")
def api_health():
    return jsonify(
        {
            "status": "healthy",
            "app": "CareerLens AI",
            "model_used": recommender.model_name,
            "careers_count": len(recommender.classes),
            "dataset_rows": int(len(dataset_df)),
        }
    )


@app.route("/api/options")
def api_options():
    return jsonify({"options": recommender.get_options(), "personas": SAMPLE_PERSONAS})


@app.route("/api/careers")
def api_careers():
    items = []
    for name in sorted(recommender.metadata.keys()):
        meta = recommender.metadata[name]
        items.append({"name": name, **meta})
    return jsonify({"count": len(items), "careers": items})


@app.route("/api/metrics")
def api_metrics():
    return jsonify(recommender.metrics)


@app.route("/api/dataset-sample")
def api_dataset_sample():
    page = max(1, int(request.args.get("page", 1)))
    page_size = max(5, min(50, int(request.args.get("page_size", 12))))
    career_filter = request.args.get("career", "").strip()

    filtered = dataset_df
    if career_filter:
        filtered = filtered[filtered["Recommended_Career"] == career_filter]

    total = len(filtered)
    total_pages = max(1, math.ceil(total / page_size))
    page = min(page, total_pages)
    start = (page - 1) * page_size
    end = start + page_size

    rows = filtered.iloc[start:end].to_dict(orient="records")
    return jsonify(
        {
            "page": page,
            "page_size": page_size,
            "total_rows": total,
            "total_pages": total_pages,
            "columns": list(dataset_df.columns),
            "rows": rows,
            "careers": sorted(dataset_df["Recommended_Career"].unique().tolist()),
        }
    )


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)

