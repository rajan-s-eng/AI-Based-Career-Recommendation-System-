# CareerLens AI — AI-Based Career Recommendation System

An end-to-end machine learning web application that predicts and ranks the **Top 5 best-fit career paths** for a candidate based on academic background, technical & soft skills, interests, and aptitude scores — complete with explainable skill-gap analysis, salary outlooks, learning roadmaps, and certification guidance.

## Mandatory Deliverables Checklist

| Deliverable | File Path | Description |
|---|---|---|
| Complete Source Code | `app.py`, `recommender.py`, `train_model.py`, `generate_dataset.py`, `career_recommendation_system.ipynb` | Full Python + Jupyter Notebook implementation |
| Dataset File | `dataset/career_recommendation_dataset.csv` (+ `dataset/career_metadata.json`) | 1,500 balanced Kaggle-schema records across 15 careers |
| Requirements File | `requirements.txt` | All required Python packages |
| Project Report PDF | `AI_Career_Recommendation_Report.pdf` | Overview, methodology, charts, and real UI/output screenshots |
| Tested Working App | `tests/test_app.py` + Flask UI at `http://127.0.0.1:5000` | Automated unit/API tests + verified web interface |

## Quick Start

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. (Optional) Regenerate dataset & retrain ML models
python generate_dataset.py
python train_model.py

# 3. Run automated tests
python -m unittest tests/test_app.py -v

# 4. Launch the web application
python app.py
# Open http://127.0.0.1:5000 in your browser
```

## Regenerating the Project Report PDF

```bash
python generate_report_pdf.py
```

## API Endpoints

- `GET /` — Interactive CareerLens AI dashboard
- `POST /recommend` — Returns Top-K ranked ML career recommendations with skill-gap analysis
- `GET /api/health` — Application & active model status
- `GET /api/options` — Available skills, interests, education levels, and sample personas
- `GET /api/careers` — Directory of all 15 careers with metadata
- `GET /api/metrics` — Model benchmark metrics and chart paths
- `GET /api/dataset-sample?page=1&page_size=12` — Paginated CSV dataset preview

## Note on Dataset

The dataset (`dataset/career_recommendation_dataset.csv`) follows the standard **Kaggle AI-Based Career Recommendation System** CSV schema (candidate demographics, education, stream, CGPA, experience, semicolon-separated skills & interests, 10 aptitude scores, and target career label). It is generated reproducibly via `generate_dataset.py` (seed = `42`) with realistic cross-domain skill overlap and Gaussian aptitude variance so classifier evaluation reflects realistic generalization.
# AI-Based-Career-Recommendation-System-
