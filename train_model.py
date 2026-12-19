"""
train_model.py
--------------
End-to-end machine learning training, evaluation, and visualization pipeline
for the AI-Based Career Recommendation System (CareerLens AI).

- Loads dataset/career_recommendation_dataset.csv
- Engineers combined text features (Skills + Interests) with TF-IDF
- One-hot encodes Education_Level and Academic_Stream
- Standard-scales numerical academic & aptitude features
- Benchmarks 4 classifiers via Stratified 5-Fold CV and 80/20 Train/Test split:
    1. Logistic Regression
    2. Random Forest Classifier
    3. Support Vector Machine (SVC with RBF kernel)
    4. Multi-Layer Perceptron (MLPClassifier)
- Exports the best pipeline (models/career_model.joblib), metrics JSON
  (models/model_metrics.json), and 4 high-resolution analytical charts
  (static/charts/*.png).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "dataset" / "career_recommendation_dataset.csv"
MODELS_DIR = BASE_DIR / "models"
CHARTS_DIR = BASE_DIR / "static" / "charts"

NUMERIC_COLS = [
    "Age",
    "CGPA",
    "Experience_Years",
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
CATEGORICAL_COLS = ["Education_Level", "Academic_Stream"]
TEXT_COL = "Combined_Text"
TARGET_COL = "Recommended_Career"

# Design system palette (CareerLens AI)
PRIMARY = "#7C3AED"
SECONDARY = "#6366F1"
ACCENT = "#EC4899"
SLATE_DARK = "#0F172A"
SLATE_MUTED = "#475569"
GRID_COLOR = "#E2E8F0"


def prepare_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create a clean copy with Combined_Text column for TF-IDF encoding."""
    out = df.copy()
    skills = out["Skills"].fillna("").astype(str).str.replace(";", " ", regex=False)
    interests = out["Interests"].fillna("").astype(str).str.replace(";", " ", regex=False)
    out[TEXT_COL] = (skills + " " + interests).str.lower()
    return out


def build_preprocessor() -> ColumnTransformer:
    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), NUMERIC_COLS),
            ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_COLS),
            (
                "txt",
                TfidfVectorizer(
                    ngram_range=(1, 2),
                    min_df=2,
                    sublinear_tf=True,
                ),
                TEXT_COL,
            ),
        ],
        remainder="drop",
    )


def style_matplotlib() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "axes.edgecolor": GRID_COLOR,
            "axes.linewidth": 0.8,
            "axes.titlesize": 13,
            "axes.titleweight": "bold",
            "axes.titlecolor": SLATE_DARK,
            "axes.labelsize": 10.5,
            "axes.labelcolor": SLATE_MUTED,
            "xtick.color": SLATE_MUTED,
            "ytick.color": SLATE_MUTED,
            "figure.facecolor": "#FFFFFF",
            "axes.facecolor": "#FFFFFF",
        }
    )


def plot_class_distribution(df: pd.DataFrame) -> None:
    counts = df[TARGET_COL].value_counts().sort_values(ascending=True)
    fig, ax = plt.subplots(figsize=(9.5, 6.2), dpi=180)
    colors = [SECONDARY if i % 2 == 0 else PRIMARY for i in range(len(counts))]
    bars = ax.barh(counts.index, counts.values, color=colors, height=0.68, edgecolor="none")
    for bar, val in zip(bars, counts.values):
        ax.text(
            val + 1.5,
            bar.get_y() + bar.get_height() / 2,
            f"{val}",
            va="center",
            fontsize=9,
            color=SLATE_DARK,
            fontweight="bold",
        )
    ax.set_title("Dataset Distribution Across 15 Career Paths (N = 1,500)", pad=14, loc="left")
    ax.set_xlabel("Number of Candidate Records")
    ax.set_xlim(0, max(counts.values) * 1.14)
    ax.xaxis.grid(True, color=GRID_COLOR, linestyle="--", linewidth=0.7)
    ax.set_axisbelow(True)
    sns.despine(left=True, bottom=False)
    fig.tight_layout()
    fig.savefig(CHARTS_DIR / "class_distribution.png", bbox_inches="tight")
    plt.close(fig)


def plot_model_comparison(results: List[Dict]) -> None:
    names = [r["model"] for r in results]
    cv_acc = [r["cv_accuracy_mean"] * 100 for r in results]
    test_acc = [r["test_accuracy"] * 100 for r in results]
    test_f1 = [r["test_f1_macro"] * 100 for r in results]

    x = np.arange(len(names))
    w = 0.25
    fig, ax = plt.subplots(figsize=(9.2, 5.0), dpi=180)

    b1 = ax.bar(x - w, cv_acc, width=w, label="5-Fold CV Accuracy", color=PRIMARY)
    b2 = ax.bar(x, test_acc, width=w, label="Test Accuracy", color=SECONDARY)
    b3 = ax.bar(x + w, test_f1, width=w, label="Test Macro F1", color=ACCENT)

    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                h + 0.45,
                f"{h:.1f}%",
                ha="center",
                va="bottom",
                fontsize=7.8,
                color=SLATE_DARK,
                fontweight="bold",
            )

    ax.set_xticks(x)
    ax.set_xticklabels(names, fontsize=9.5)
    min_val = min(min(cv_acc), min(test_acc), min(test_f1))
    ax.set_ylim(max(0, min_val - 6), 103.5)
    ax.set_ylabel("Score (%)")
    ax.set_title("Model Benchmark: 5-Fold Cross-Validation vs. Held-Out Test Set", pad=14, loc="left")
    ax.yaxis.grid(True, color=GRID_COLOR, linestyle="--", linewidth=0.7)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.02))
    sns.despine(left=True)
    fig.tight_layout()
    fig.savefig(CHARTS_DIR / "model_comparison.png", bbox_inches="tight")
    plt.close(fig)


def plot_confusion_matrix(y_true, y_pred, labels: List[str], best_name: str) -> None:
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    short_labels = [
        lbl.replace(" Engineer", " Eng.")
        .replace(" Developer", " Dev.")
        .replace(" Specialist", " Spec.")
        .replace(" Analyst", " Anl.")
        .replace("Designer", "Des.")
        .replace("Business Intelligence", "BI")
        .replace("Healthcare Informatics", "Health Info.")
        .replace("Robotics & Embedded", "Robotics")
        .replace("Digital Marketing", "Dig. Mktg.")
        .replace("Cloud & DevOps", "Cloud/DevOps")
        .replace("Cybersecurity", "Cybersec.")
        .replace("Full-Stack Web", "Full-Stack")
        for lbl in labels
    ]

    fig, ax = plt.subplots(figsize=(9.8, 8.0), dpi=180)
    cmap = sns.light_palette(PRIMARY, as_cmap=True)
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap=cmap,
        cbar=True,
        xticklabels=short_labels,
        yticklabels=short_labels,
        linewidths=0.5,
        linecolor="#F1F5F9",
        ax=ax,
        annot_kws={"size": 8.2},
    )
    ax.set_xlabel("Predicted Career")
    ax.set_ylabel("Actual Career")
    ax.set_title(f"Confusion Matrix — {best_name} (Test Set, n = {len(y_true)})", pad=14, loc="left")
    plt.xticks(rotation=38, ha="right", fontsize=8.5)
    plt.yticks(rotation=0, fontsize=8.5)
    fig.tight_layout()
    fig.savefig(CHARTS_DIR / "confusion_matrix.png", bbox_inches="tight")
    plt.close(fig)


def plot_feature_importance(rf_pipeline: Pipeline) -> List[Dict]:
    pre = rf_pipeline.named_steps["preprocessor"]
    clf = rf_pipeline.named_steps["classifier"]
    feature_names = pre.get_feature_names_out()
    importances = clf.feature_importances_

    clean_names = []
    for name in feature_names:
        if name.startswith("num__"):
            clean_names.append(name.replace("num__", "").replace("_", " "))
        elif name.startswith("cat__"):
            clean_names.append(name.replace("cat__", "").replace("_", " "))
        elif name.startswith("txt__"):
            clean_names.append("Skill/Interest: " + name.replace("txt__", ""))
        else:
            clean_names.append(name)

    top_idx = np.argsort(importances)[-16:][::-1]
    top_features = [
        {"feature": clean_names[i], "importance": round(float(importances[i]), 4)}
        for i in top_idx
    ]

    fig, ax = plt.subplots(figsize=(9.5, 6.0), dpi=180)
    labels = [f["feature"] for f in top_features][::-1]
    vals = [f["importance"] * 100 for f in top_features][::-1]
    colors = [PRIMARY if "Score" in l or "CGPA" in l else SECONDARY for l in labels]
    bars = ax.barh(labels, vals, color=colors, height=0.68)
    for bar, val in zip(bars, vals):
        ax.text(
            val + 0.08,
            bar.get_y() + bar.get_height() / 2,
            f"{val:.2f}%",
            va="center",
            fontsize=8.2,
            color=SLATE_DARK,
            fontweight="bold",
        )
    ax.set_xlabel("Relative Importance (%)")
    ax.set_title("Top 16 Predictive Features (Random Forest Importance)", pad=14, loc="left")
    ax.xaxis.grid(True, color=GRID_COLOR, linestyle="--", linewidth=0.7)
    ax.set_axisbelow(True)
    ax.set_xlim(0, max(vals) * 1.18)
    sns.despine(left=True)
    fig.tight_layout()
    fig.savefig(CHARTS_DIR / "feature_importance.png", bbox_inches="tight")
    plt.close(fig)
    return top_features


def plot_aptitude_heatmap(df: pd.DataFrame) -> None:
    apt_cols = [c for c in NUMERIC_COLS if c.endswith("_Score")]
    grouped = df.groupby(TARGET_COL)[apt_cols].mean()
    grouped.columns = [c.replace("_Score", "").replace("_", " ") for c in apt_cols]

    fig, ax = plt.subplots(figsize=(10.2, 6.8), dpi=180)
    cmap = sns.diverging_palette(255, 325, s=80, l=50, as_cmap=True)
    sns.heatmap(
        grouped,
        annot=True,
        fmt=".1f",
        cmap="PuRd",
        linewidths=0.4,
        linecolor="#F8FAFC",
        ax=ax,
        annot_kws={"size": 7.8},
    )
    ax.set_title("Average Aptitude Profile by Career Path (1–10 Scale)", pad=14, loc="left")
    ax.set_xlabel("Aptitude Dimension")
    ax.set_ylabel("")
    plt.xticks(rotation=30, ha="right", fontsize=8.8)
    plt.yticks(rotation=0, fontsize=8.8)
    fig.tight_layout()
    fig.savefig(CHARTS_DIR / "aptitude_heatmap.png", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Dataset not found at {DATA_PATH}. Run generate_dataset.py first.")

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    CHARTS_DIR.mkdir(parents=True, exist_ok=True)
    style_matplotlib()

    df = pd.read_csv(DATA_PATH)
    df_feat = prepare_features(df)

    feature_cols = NUMERIC_COLS + CATEGORICAL_COLS + [TEXT_COL]
    X = df_feat[feature_cols]
    y = df_feat[TARGET_COL]
    class_labels = sorted(y.unique().tolist())

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    candidates = {
        "Logistic Regression": LogisticRegression(max_iter=1500, C=2.0, random_state=42),
        "Random Forest": RandomForestClassifier(
            n_estimators=250, max_depth=None, min_samples_leaf=1, random_state=42, n_jobs=1
        ),
        "Support Vector Machine": CalibratedClassifierCV(
            SVC(kernel="rbf", C=3.0, random_state=42), cv=3
        ),
        "Neural Network (MLP)": MLPClassifier(
            hidden_layer_sizes=(128, 64),
            activation="relu",
            max_iter=500,
            early_stopping=True,
            random_state=42,
        ),
    }

    results = []
    fitted_pipelines: Dict[str, Pipeline] = {}

    for name, estimator in candidates.items():
        pipe = Pipeline(
            steps=[
                ("preprocessor", build_preprocessor()),
                ("classifier", estimator),
            ]
        )
        cv_scores = cross_val_score(pipe, X_train, y_train, cv=cv, scoring="accuracy", n_jobs=1)
        pipe.fit(X_train, y_train)
        y_pred = pipe.predict(X_test)

        entry = {
            "model": name,
            "cv_accuracy_mean": round(float(cv_scores.mean()), 4),
            "cv_accuracy_std": round(float(cv_scores.std()), 4),
            "test_accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
            "test_precision_macro": round(float(precision_score(y_test, y_pred, average="macro")), 4),
            "test_recall_macro": round(float(recall_score(y_test, y_pred, average="macro")), 4),
            "test_f1_macro": round(float(f1_score(y_test, y_pred, average="macro")), 4),
        }
        results.append(entry)
        fitted_pipelines[name] = pipe
        print(
            f"{name:24s} | CV Acc: {entry['cv_accuracy_mean']*100:.2f}% "
            f"(±{entry['cv_accuracy_std']*100:.2f}%) | "
            f"Test Acc: {entry['test_accuracy']*100:.2f}% | "
            f"Macro F1: {entry['test_f1_macro']*100:.2f}%"
        )

    # Select best model by CV accuracy, breaking ties by test F1
    best_entry = max(results, key=lambda r: (r["cv_accuracy_mean"], r["test_f1_macro"]))
    best_name = best_entry["model"]
    best_pipe = fitted_pipelines[best_name]
    y_best_pred = best_pipe.predict(X_test)

    # Save best model artifact
    artifact_path = MODELS_DIR / "career_model.joblib"
    joblib.dump(
        {
            "pipeline": best_pipe,
            "model_name": best_name,
            "classes": list(best_pipe.classes_),
            "numeric_cols": NUMERIC_COLS,
            "categorical_cols": CATEGORICAL_COLS,
        },
        artifact_path,
    )

    # Generate analytical charts
    plot_class_distribution(df)
    plot_model_comparison(results)
    plot_confusion_matrix(y_test, y_best_pred, class_labels, best_name)
    top_features = plot_feature_importance(fitted_pipelines["Random Forest"])
    plot_aptitude_heatmap(df)

    # Per-class report
    cls_report = classification_report(y_test, y_best_pred, output_dict=True)

    # Save metrics metadata
    metrics_payload = {
        "dataset_summary": {
            "rows": int(len(df)),
            "columns": int(len(df.columns)),
            "careers": int(df[TARGET_COL].nunique()),
            "train_size": int(len(X_train)),
            "test_size": int(len(X_test)),
            "education_levels": sorted(df["Education_Level"].unique().tolist()),
            "academic_streams": sorted(df["Academic_Stream"].unique().tolist()),
            "missing_values": int(df.isna().sum().sum()),
            "avg_cgpa": round(float(df["CGPA"].mean()), 2),
        },
        "best_model": best_name,
        "best_metrics": best_entry,
        "model_comparison": results,
        "top_features": top_features,
        "per_class_report": {
            k: {
                "precision": round(float(v["precision"]), 4),
                "recall": round(float(v["recall"]), 4),
                "f1_score": round(float(v["f1-score"]), 4),
                "support": int(v["support"]),
            }
            for k, v in cls_report.items()
            if k in class_labels
        },
        "charts": [
            "class_distribution.png",
            "model_comparison.png",
            "confusion_matrix.png",
            "feature_importance.png",
            "aptitude_heatmap.png",
        ],
    }

    metrics_path = MODELS_DIR / "model_metrics.json"
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(metrics_payload, f, indent=2)

    print(f"\nBest model selected: {best_name}")
    print(f"Saved model artifact: {artifact_path}")
    print(f"Saved metrics report: {metrics_path}")
    print(f"Saved 5 charts to: {CHARTS_DIR}")


if __name__ == "__main__":
    main()
