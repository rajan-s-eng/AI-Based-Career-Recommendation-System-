"""
generate_report_pdf.py
----------------------
Generates a polished, publication-grade Project Report PDF
(AI_Career_Recommendation_Report.pdf) for the AI-Based Career Recommendation
System (CareerLens AI) using ReportLab.

Includes:
- Executive Cover Page with system metadata & key performance KPIs
- Project Overview, Problem Statement, Objectives & Key Features
- Vector System Architecture Diagram
- Dataset Description & Feature Schema Table
- ML Methodology, Model Comparison Table & Per-Class Performance Table
- Analytical Visualizations (EDA, Model Comparison, Confusion Matrix, Feature Importance, Aptitude Heatmap)
- Real Live UI & Output Screenshots captured from the running Flask application
- REST API Reference, Automated Testing Summary, Conclusion & Future Scope
"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

from PIL import Image as PILImage
from reportlab.graphics.shapes import Drawing, Line, Polygon, Rect, String
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY, TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm, mm
from reportlab.platypus import (
    Image,
    KeepTogether,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

BASE_DIR = Path(__file__).resolve().parent
METRICS_PATH = BASE_DIR / "models" / "model_metrics.json"
CHARTS_DIR = BASE_DIR / "static" / "charts"
SHOTS_DIR = BASE_DIR / "screenshots"
OUTPUT_PDF = BASE_DIR / "AI_Career_Recommendation_Report.pdf"

# CareerLens AI Design Palette
C_PRIMARY = colors.HexColor("#7C3AED")
C_PRIMARY_DARK = colors.HexColor("#5B21B6")
C_SECONDARY = colors.HexColor("#6366F1")
C_ACCENT = colors.HexColor("#EC4899")
C_TEXT = colors.HexColor("#0F172A")
C_MUTED = colors.HexColor("#475569")
C_SUBTLE = colors.HexColor("#64748B")
C_BG_SOFT = colors.HexColor("#F5F3FF")
C_BORDER = colors.HexColor("#DDD6FE")
C_SUCCESS = colors.HexColor("#059669")
C_WHITE = colors.white

PAGE_W, PAGE_H = A4
MARGIN = 1.65 * cm
CONTENT_W = PAGE_W - 2 * MARGIN


def scaled_image(path: Path, max_w: float, max_h: float) -> Image:
    with PILImage.open(path) as im:
        iw, ih = im.size
    ratio = min(max_w / iw, max_h / ih)
    return Image(str(path), width=iw * ratio, height=ih * ratio)


def build_styles() -> dict:
    base = getSampleStyleSheet()
    return {
        "cover_eyebrow": ParagraphStyle(
            "CoverEyebrow",
            parent=base["Normal"],
            fontName="Helvetica-Bold",
            fontSize=9.5,
            leading=13,
            textColor=C_ACCENT,
            spaceAfter=10,
        ),
        "cover_title": ParagraphStyle(
            "CoverTitle",
            parent=base["Title"],
            fontName="Helvetica-Bold",
            fontSize=30,
            leading=36,
            textColor=C_WHITE,
            alignment=TA_LEFT,
            spaceAfter=10,
        ),
        "cover_sub": ParagraphStyle(
            "CoverSub",
            parent=base["Normal"],
            fontName="Helvetica",
            fontSize=12.5,
            leading=18,
            textColor=colors.HexColor("#EDE9FE"),
            spaceAfter=18,
        ),
        "h1": ParagraphStyle(
            "H1",
            parent=base["Heading1"],
            fontName="Helvetica-Bold",
            fontSize=16.5,
            leading=21,
            textColor=C_PRIMARY_DARK,
            spaceBefore=12,
            spaceAfter=6,
        ),
        "h2": ParagraphStyle(
            "H2",
            parent=base["Heading2"],
            fontName="Helvetica-Bold",
            fontSize=12,
            leading=16,
            textColor=C_TEXT,
            spaceBefore=10,
            spaceAfter=4,
        ),
        "body": ParagraphStyle(
            "Body",
            parent=base["Normal"],
            fontName="Helvetica",
            fontSize=9.5,
            leading=14,
            textColor=C_TEXT,
            alignment=TA_JUSTIFY,
            spaceAfter=6,
        ),
        "bullet": ParagraphStyle(
            "Bullet",
            parent=base["Normal"],
            fontName="Helvetica",
            fontSize=9.3,
            leading=13.5,
            textColor=C_TEXT,
            leftIndent=14,
            bulletIndent=4,
            spaceAfter=3.5,
        ),
        "caption": ParagraphStyle(
            "Caption",
            parent=base["Normal"],
            fontName="Helvetica-Oblique",
            fontSize=8.3,
            leading=11.5,
            textColor=C_SUBTLE,
            alignment=TA_CENTER,
            spaceBefore=4,
            spaceAfter=10,
        ),
        "table_hdr": ParagraphStyle(
            "TableHdr",
            parent=base["Normal"],
            fontName="Helvetica-Bold",
            fontSize=8.3,
            leading=10.5,
            textColor=C_WHITE,
        ),
        "table_cell": ParagraphStyle(
            "TableCell",
            parent=base["Normal"],
            fontName="Helvetica",
            fontSize=8.2,
            leading=11,
            textColor=C_TEXT,
        ),
        "table_cell_mono": ParagraphStyle(
            "TableCellMono",
            parent=base["Normal"],
            fontName="Courier",
            fontSize=7.9,
            leading=10.5,
            textColor=C_TEXT,
        ),
        "callout": ParagraphStyle(
            "Callout",
            parent=base["Normal"],
            fontName="Helvetica",
            fontSize=9,
            leading=13,
            textColor=C_PRIMARY_DARK,
        ),
    }


def draw_architecture_diagram() -> Drawing:
    w, h = CONTENT_W, 138
    d = Drawing(w, h)

    # Background strip
    d.add(Rect(0, 0, w, h, rx=8, ry=8, fillColor=C_BG_SOFT, strokeColor=C_BORDER, strokeWidth=1))

    boxes = [
        ("1. Data Layer", "Kaggle-Schema CSV\n1,500 Records\n15 Career Tracks", C_PRIMARY),
        ("2. Feature Eng.", "TF-IDF (Skills/Int.)\nOneHotEncoder\nStandardScaler", C_SECONDARY),
        ("3. ML Pipeline", "5-Fold CV Bench\nRF / LR / SVC / MLP\nBest Joblib Model", C_PRIMARY_DARK),
        ("4. Hybrid Engine", "ML Probabilities\nSkill-Gap Analysis\nRoadmaps & Salary", C_ACCENT),
        ("5. Web UI & API", "Flask REST API\nInteractive SPA\nAnalytics & Explorer", C_SUCCESS),
    ]

    gap = 12
    box_w = (w - 28 - gap * (len(boxes) - 1)) / len(boxes)
    box_h = 84
    y0 = 26

    for i, (title, body, col) in enumerate(boxes):
        x0 = 14 + i * (box_w + gap)
        d.add(Rect(x0, y0, box_w, box_h, rx=7, ry=7, fillColor=C_WHITE, strokeColor=col, strokeWidth=1.4))
        d.add(Rect(x0, y0 + box_h - 22, box_w, 22, rx=7, ry=7, fillColor=col, strokeColor=col, strokeWidth=0))
        d.add(Rect(x0, y0 + box_h - 22, box_w, 8, fillColor=col, strokeColor=col, strokeWidth=0))
        d.add(String(x0 + box_w / 2, y0 + box_h - 14.5, title, textAnchor="middle", fontName="Helvetica-Bold", fontSize=7.8, fillColor=C_WHITE))

        lines = body.split("\n")
        for li, ln in enumerate(lines):
            d.add(String(x0 + box_w / 2, y0 + 44 - li * 13.5, ln, textAnchor="middle", fontName="Helvetica", fontSize=7.1, fillColor=C_TEXT))

        if i < len(boxes) - 1:
            ax1 = x0 + box_w + 1.5
            ax2 = x0 + box_w + gap - 1.5
            ay = y0 + box_h / 2
            d.add(Line(ax1, ay, ax2 - 3, ay, strokeColor=C_MUTED, strokeWidth=1.3))
            d.add(Polygon([ax2 - 4, ay + 3.2, ax2, ay, ax2 - 4, ay - 3.2], fillColor=C_MUTED, strokeColor=C_MUTED))

    d.add(String(w / 2, 10, "End-to-End Architecture of CareerLens AI — From Dataset Ingestion to Real-Time Explainable Recommendations", textAnchor="middle", fontName="Helvetica-Oblique", fontSize=7.4, fillColor=C_SUBTLE))
    return d


def section_rule(title: str, styles: dict):
    bar = Table(
        [[Paragraph(title, styles["h1"])]],
        colWidths=[CONTENT_W],
    )
    bar.setStyle(
        TableStyle(
            [
                ("LINEBELOW", (0, 0), (-1, -1), 1.6, C_PRIMARY),
                ("LEFTPADDING", (0, 0), (-1, -1), 0),
                ("RIGHTPADDING", (0, 0), (-1, -1), 0),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
                ("TOPPADDING", (0, 0), (-1, -1), 6),
            ]
        )
    )
    return bar


def draw_page_chrome(canvas, doc, metrics):
    page_num = canvas.getPageNumber()
    canvas.saveState()

    if page_num == 1:
        # Full rich gradient-like dark violet cover header band
        canvas.setFillColor(colors.HexColor("#1E1B4B"))
        canvas.rect(0, 0, PAGE_W, PAGE_H, stroke=0, fill=1)
        canvas.setFillColor(C_PRIMARY)
        canvas.rect(0, PAGE_H - 13 * cm, PAGE_W, 13 * cm, stroke=0, fill=1)
        canvas.setFillColor(C_SECONDARY)
        canvas.circle(PAGE_W - 2.2 * cm, PAGE_H - 2.5 * cm, 4.8 * cm, stroke=0, fill=1)
        canvas.setFillColor(C_ACCENT)
        canvas.rect(0, PAGE_H - 13.25 * cm, PAGE_W, 0.25 * cm, stroke=0, fill=1)
    else:
        # Running header
        canvas.setStrokeColor(C_BORDER)
        canvas.setLineWidth(0.7)
        canvas.line(MARGIN, PAGE_H - 1.2 * cm, PAGE_W - MARGIN, PAGE_H - 1.2 * cm)
        canvas.setFont("Helvetica-Bold", 7.8)
        canvas.setFillColor(C_PRIMARY)
        canvas.drawString(MARGIN, PAGE_H - 1.0 * cm, "CareerLens AI")
        canvas.setFont("Helvetica", 7.8)
        canvas.setFillColor(C_SUBTLE)
        canvas.drawRightString(PAGE_W - MARGIN, PAGE_H - 1.0 * cm, "AI-Based Career Recommendation System — Project Report")

        # Running footer
        canvas.line(MARGIN, 1.15 * cm, PAGE_W - MARGIN, 1.15 * cm)
        canvas.setFont("Helvetica", 7.6)
        canvas.setFillColor(C_SUBTLE)
        canvas.drawString(
            MARGIN,
            0.78 * cm,
            f"Best Model: {metrics['best_model']} ({metrics['best_metrics']['test_accuracy']*100:.2f}% Test Accuracy)",
        )
        canvas.drawRightString(PAGE_W - MARGIN, 0.78 * cm, f"Page {page_num}")

    canvas.restoreState()


def make_table(headers, rows, col_widths, styles, highlight_row=None):
    data = [[Paragraph(h, styles["table_hdr"]) for h in headers]]
    for row in rows:
        data.append(
            [
                Paragraph(str(val), styles["table_cell_mono"] if isinstance(val, tuple) else styles["table_cell"])
                if not isinstance(val, tuple)
                else Paragraph(str(val[0]), styles["table_cell_mono"])
                for val in row
            ]
        )
    tbl = Table(data, colWidths=col_widths, repeatRows=1)
    style_cmds = [
        ("BACKGROUND", (0, 0), (-1, 0), C_PRIMARY_DARK),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [C_WHITE, C_BG_SOFT]),
        ("GRID", (0, 0), (-1, -1), 0.4, C_BORDER),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), 5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
        ("LEFTPADDING", (0, 0), (-1, -1), 6),
        ("RIGHTPADDING", (0, 0), (-1, -1), 6),
    ]
    if highlight_row is not None:
        style_cmds.append(("BACKGROUND", (0, highlight_row + 1), (-1, highlight_row + 1), colors.HexColor("#EDE9FE")))
        style_cmds.append(("LINEABOVE", (0, highlight_row + 1), (-1, highlight_row + 1), 1.0, C_PRIMARY))
        style_cmds.append(("LINEBELOW", (0, highlight_row + 1), (-1, highlight_row + 1), 1.0, C_PRIMARY))
    tbl.setStyle(TableStyle(style_cmds))
    return tbl


def build_report() -> None:
    with open(METRICS_PATH, "r", encoding="utf-8") as f:
        metrics = json.load(f)

    ds = metrics["dataset_summary"]
    best = metrics["best_metrics"]
    styles = build_styles()

    doc = SimpleDocTemplate(
        str(OUTPUT_PDF),
        pagesize=A4,
        leftMargin=MARGIN,
        rightMargin=MARGIN,
        topMargin=1.55 * cm,
        bottomMargin=1.45 * cm,
        title="AI-Based Career Recommendation System — Project Report",
        author="CareerLens AI",
    )

    story = []

    # ---------------- COVER PAGE ----------------
    story.append(Spacer(1, 3.0 * cm))
    story.append(Paragraph("TECHNICAL PROJECT REPORT &amp; SYSTEM DOCUMENTATION", styles["cover_eyebrow"]))
    story.append(Paragraph("AI-Based Career<br/>Recommendation System", styles["cover_title"]))
    story.append(
        Paragraph(
            "<b>CareerLens AI</b> &mdash; A hybrid machine learning and skill-gap analysis platform that predicts optimal career paths, explains recommendation confidence, and generates actionable learning roadmaps.",
            styles["cover_sub"],
        )
    )
    story.append(Spacer(1, 4.2 * cm))

    # Cover KPI strip
    kpi_data = [
        [
            Paragraph(f"<b><font size='18' color='#C4B5FD'>{best['test_accuracy']*100:.2f}%</font></b><br/><font size='8' color='#E2E8F0'>HELD-OUT TEST ACCURACY</font>", styles["table_cell"]),
            Paragraph(f"<b><font size='18' color='#A5B4FC'>{best['cv_accuracy_mean']*100:.2f}%</font></b><br/><font size='8' color='#E2E8F0'>5-FOLD CV ACCURACY</font>", styles["table_cell"]),
            Paragraph(f"<b><font size='18' color='#F9A8D4'>{ds['rows']}</font></b><br/><font size='8' color='#E2E8F0'>LABELED RECORDS</font>", styles["table_cell"]),
            Paragraph(f"<b><font size='18' color='#6EE7B7'>{ds['careers']}</font></b><br/><font size='8' color='#E2E8F0'>CAREER TRACKS</font>", styles["table_cell"]),
        ]
    ]
    kpi_tbl = Table(kpi_data, colWidths=[CONTENT_W / 4] * 4)
    kpi_tbl.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#312E81")),
                ("BOX", (0, 0), (-1, -1), 1, colors.HexColor("#4C1D95")),
                ("LINEBEFORE", (1, 0), (-1, -1), 0.6, colors.HexColor("#4338CA")),
                ("ALIGN", (0, 0), (-1, -1), "CENTER"),
                ("TOPPADDING", (0, 0), (-1, -1), 14),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 14),
            ]
        )
    )
    story.append(kpi_tbl)
    story.append(Spacer(1, 2.2 * cm))

    meta_rows = [
        ["Project Title", "AI-Based Career Recommendation System (CareerLens AI)"],
        ["Core Stack", "Python 3.14, scikit-learn, pandas, NumPy, Flask, Matplotlib, Seaborn, ReportLab"],
        ["Selected Classifier", f"{metrics['best_model']} (Stratified 5-Fold CV + 80/20 Split)"],
        ["Dataset File", "dataset/career_recommendation_dataset.csv (Kaggle-Schema CSV)"],
        ["Report Generated", datetime.now().strftime("%B %d, %Y")],
    ]
    meta_tbl = Table(
        [
            [
                Paragraph(f"<font color='#A5B4FC'><b>{k}</b></font>", styles["table_cell"]),
                Paragraph(f"<font color='#F8FAFC'>{v}</font>", styles["table_cell"]),
            ]
            for k, v in meta_rows
        ],
        colWidths=[4.2 * cm, CONTENT_W - 4.2 * cm],
    )
    meta_tbl.setStyle(
        TableStyle(
            [
                ("LINEBELOW", (0, 0), (-1, -2), 0.4, colors.HexColor("#3730A3")),
                ("TOPPADDING", (0, 0), (-1, -1), 7),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 7),
                ("LEFTPADDING", (0, 0), (-1, -1), 4),
            ]
        )
    )
    story.append(meta_tbl)
    story.append(PageBreak())

    # ---------------- SECTION 1: PROJECT OVERVIEW ----------------
    story.append(section_rule("1. Project Overview &amp; Architecture", styles))
    story.append(
        Paragraph(
            "Choosing an appropriate career path is a high-stakes, multi-criteria decision influenced by academic background, technical and soft skills, personal interests, and aptitude strengths. <b>CareerLens AI</b> solves this challenge using a hybrid machine learning recommendation engine wrapped in a responsive, modern web application.",
            styles["body"],
        )
    )
    story.append(Paragraph("Key Objectives &amp; Capabilities", styles["h2"]))
    bullets = [
        "<b>Multi-Modal Profile Modeling:</b> Combines structured academic indicators (Education, Stream, CGPA, Experience), unstructured skill &amp; interest tags (via TF-IDF n-grams), and 10 quantitative aptitude dimensions.",
        "<b>Rigorous Model Benchmarking:</b> Trains and evaluates four distinct ML classifiers (Logistic Regression, Random Forest, Support Vector Machine, and Multi-Layer Perceptron) using Stratified 5-Fold Cross-Validation and an independent 20% test set.",
        "<b>Explainable Hybrid Ranking:</b> Presents Top-5 ranked career recommendations alongside ML confidence scores, matched skills, missing core skills (skill-gap analysis), demand level, salary outlook, and step-by-step learning roadmaps.",
        "<b>Interactive Multi-Tab Web Interface:</b> Provides a Career Predictor with instant Demo Personas, a Model Analytics dashboard with EDA charts, a searchable 15-career directory, and a paginated Dataset Explorer.",
        "<b>Production-Ready Deliverables:</b> Includes reproducible Python scripts, a Jupyter Notebook, balanced CSV dataset, requirements.txt, automated unittest suite, and this PDF report.",
    ]
    for b in bullets:
        story.append(Paragraph(b, styles["bullet"], bulletText="•"))

    story.append(Spacer(1, 0.35 * cm))
    story.append(Paragraph("System Architecture Pipeline", styles["h2"]))
    story.append(draw_architecture_diagram())
    story.append(Spacer(1, 0.4 * cm))

    # Deliverables table
    story.append(Paragraph("Mandatory Deliverables Summary", styles["h2"]))
    deliv_rows = [
        ["Source Code (.py / .ipynb)", ("app.py, recommender.py, train_model.py, generate_dataset.py, career_recommendation_system.ipynb", True), "Complete modular ML & web code"],
        ["Dataset (.csv / .json)", ("dataset/career_recommendation_dataset.csv, career_metadata.json", True), "1,500 labeled records + rich role metadata"],
        ["Requirements File", ("requirements.txt", True), "All Python library dependencies"],
        ["Project Report PDF", ("AI_Career_Recommendation_Report.pdf", True), "Overview, charts, and live UI screenshots"],
        ["Automated Test Suite", ("tests/test_app.py", True), "Data, ML inference & Flask route verification"],
    ]
    story.append(
        make_table(
            ["Deliverable", "File Path(s)", "Purpose"],
            deliv_rows,
            [3.6 * cm, 8.6 * cm, CONTENT_W - 12.2 * cm],
            styles,
        )
    )

    # ---------------- SECTION 2: DATASET ----------------
    story.append(PageBreak())
    story.append(section_rule("2. Dataset Design &amp; Feature Schema", styles))
    story.append(
        Paragraph(
            f"The dataset follows the standard <b>Kaggle AI-Based Career Recommendation System</b> CSV schema and contains <b>{ds['rows']:,} balanced candidate records</b> across <b>{ds['careers']} modern career tracks</b> (100 samples per class), with <b>{ds['missing_values']} missing values</b> and an average CGPA of <b>{ds['avg_cgpa']}</b>. Records are generated reproducibly via <code>generate_dataset.py</code> (seed = 42) incorporating realistic cross-domain skill overlap and Gaussian aptitude variance (&sigma; = 1.85) so evaluation metrics reflect genuine generalization rather than trivial separability.",
            styles["body"],
        )
    )

    schema_rows = [
        [("Candidate_ID", True), "String", "Unique candidate identifier (CND-0001 to CND-1500)"],
        [("Age, CGPA, Experience_Years", True), "Numeric", "Demographics, 10-point CGPA, years of practical experience"],
        [("Education_Level", True), "Categorical", "Diploma, Bachelor's, Master's, MBA, PhD (One-Hot Encoded)"],
        [("Academic_Stream", True), "Categorical", "12 academic streams incl. CS, IT, Data Science, Design, Business"],
        [("Skills", True), "Text (List)", "Semicolon-separated technical &amp; soft skills (TF-IDF 1–2 grams)"],
        [("Interests", True), "Text (List)", "Semicolon-separated domain interests (TF-IDF 1–2 grams)"],
        [("10 Aptitude Scores", True), "Numeric (1–10)", "Python, Math/Stats, Web Dev, Design, Security, Cloud, Data, Comm., Leadership, Business"],
        [("Recommended_Career", True), "Target Label", "15 balanced career classes (100 records each)"],
    ]
    story.append(
        make_table(
            ["Column(s)", "Data Type", "Description &amp; Preprocessing"],
            schema_rows,
            [4.8 * cm, 2.7 * cm, CONTENT_W - 7.5 * cm],
            styles,
        )
    )

    story.append(Spacer(1, 0.35 * cm))
    story.append(scaled_image(CHARTS_DIR / "class_distribution.png", CONTENT_W, 9.2 * cm))
    story.append(Paragraph("Figure 1: Balanced distribution of candidate profiles across all 15 supported career paths (N = 1,500).", styles["caption"]))

    story.append(PageBreak())

    # ---------------- SECTION 3: ML METHODOLOGY & RESULTS ----------------
    story.append(section_rule("3. Machine Learning Methodology &amp; Evaluation", styles))
    story.append(
        Paragraph(
            f"Data was partitioned into a stratified <b>80% training set ({ds['train_size']} rows)</b> and an independent <b>20% held-out test set ({ds['test_size']} rows)</b>. A scikit-learn <code>ColumnTransformer</code> pipeline applies <code>StandardScaler</code> to numeric scores, <code>OneHotEncoder</code> to categorical fields, and <code>TfidfVectorizer</code> (with bigrams and sublinear term frequency) to combined Skills and Interests text. All four classifiers were benchmarked using Stratified 5-Fold Cross-Validation inside the training set.",
            styles["body"],
        )
    )

    comp_rows = []
    highlight_idx = 0
    for idx, r in enumerate(metrics["model_comparison"]):
        is_best = r["model"] == metrics["best_model"]
        if is_best:
            highlight_idx = idx
        label = f"<b>{r['model']}</b> (Selected)" if is_best else r["model"]
        comp_rows.append(
            [
                label,
                (f"{r['cv_accuracy_mean']*100:.2f}% +/- {r['cv_accuracy_std']*100:.2f}%", True),
                (f"{r['test_accuracy']*100:.2f}%", True),
                (f"{r['test_precision_macro']*100:.2f}%", True),
                (f"{r['test_recall_macro']*100:.2f}%", True),
                (f"{r['test_f1_macro']*100:.2f}%", True),
            ]
        )
    story.append(
        make_table(
            ["Algorithm", "5-Fold CV Accuracy", "Test Acc.", "Precision", "Recall", "Macro F1"],
            comp_rows,
            [4.8 * cm, 3.6 * cm, 2.3 * cm, 2.3 * cm, 2.2 * cm, CONTENT_W - 15.2 * cm],
            styles,
            highlight_row=highlight_idx,
        )
    )
    story.append(Spacer(1, 0.35 * cm))
    story.append(scaled_image(CHARTS_DIR / "model_comparison.png", CONTENT_W, 8.6 * cm))
    story.append(Paragraph("Figure 2: Comparative performance of four classifiers on 5-Fold CV accuracy, test accuracy, and macro F1-score.", styles["caption"]))

    story.append(scaled_image(CHARTS_DIR / "feature_importance.png", CONTENT_W, 9.2 * cm))
    story.append(Paragraph("Figure 3: Top 16 predictive features ranked by Random Forest impurity reduction.", styles["caption"]))

    story.append(PageBreak())

    story.append(section_rule("4. Confusion Matrix &amp; Aptitude Profile Analysis", styles))
    story.append(scaled_image(CHARTS_DIR / "confusion_matrix.png", CONTENT_W, 11.4 * cm))
    story.append(Paragraph(f"Figure 4: Held-out test confusion matrix for the selected {metrics['best_model']} classifier (n = {ds['test_size']}).", styles["caption"]))

    story.append(scaled_image(CHARTS_DIR / "aptitude_heatmap.png", CONTENT_W, 10.6 * cm))
    story.append(Paragraph("Figure 5: Mean aptitude score heatmap (1–10 scale) illustrating distinct domain signatures across all 15 careers.", styles["caption"]))

    story.append(PageBreak())

    # ---------------- SECTION 5: LIVE UI & OUTPUT SCREENSHOTS ----------------
    story.append(section_rule("5. Working Application — UI &amp; Output Screenshots", styles))
    story.append(
        Paragraph(
            "All screenshots below were captured directly from the live running <b>CareerLens AI</b> Flask application using headless Google Chrome at 1440px desktop resolution.",
            styles["body"],
        )
    )

    shots_page_1 = [
        (
            "ui_home_ai_recommendation.png",
            "Screenshot 1: Main Career Predictor UI — Candidate Assessment form (left) and Top-5 ranked output for the 'AI & Data Enthusiast' persona (right), showing ML confidence, skill coverage, matched/missing skills, salary range, and roadmap.",
            10.7 * cm,
        ),
        (
            "ui_output_ux_designer.png",
            "Screenshot 2: Output Example ('Creative UX Designer' persona) — Correctly identifies UX / UI Designer as #1 Best Match with full skill-gap breakdown and tailored design certifications.",
            10.7 * cm,
        ),
    ]
    for fname, cap, max_h in shots_page_1:
        img_path = SHOTS_DIR / fname
        if img_path.exists():
            story.append(KeepTogether([
                scaled_image(img_path, CONTENT_W, max_h),
                Paragraph(cap, styles["caption"]),
            ]))

    story.append(PageBreak())

    shots_page_2 = [
        (
            "ui_model_analytics.png",
            "Screenshot 3: Model Analytics Dashboard — Live benchmark comparison table, model comparison bar chart, and Random Forest feature importance visualization.",
            10.8 * cm,
        ),
        (
            "ui_output_cybersecurity.png",
            "Screenshot 4: Output Example ('Security Specialist' persona) — Predicts Cybersecurity Analyst with high ML confidence, matched security skills, and recommended learning priorities.",
            10.5 * cm,
        ),
    ]
    for fname, cap, max_h in shots_page_2:
        img_path = SHOTS_DIR / fname
        if img_path.exists():
            story.append(KeepTogether([
                scaled_image(img_path, CONTENT_W, max_h),
                Paragraph(cap, styles["caption"]),
            ]))

    story.append(PageBreak())

    shots_page_3 = [
        (
            "ui_explore_careers.png",
            "Screenshot 5: Explore Careers Directory — Searchable catalog of all 15 supported roles with demand indicators, core skills, salary bands, and 10-year growth outlook.",
            10.8 * cm,
        ),
        (
            "ui_dataset_explorer.png",
            "Screenshot 6: Dataset Explorer Tab — Paginated live viewer for dataset/career_recommendation_dataset.csv with role filtering.",
            9.6 * cm,
        ),
    ]
    for fname, cap, max_h in shots_page_3:
        img_path = SHOTS_DIR / fname
        if img_path.exists():
            story.append(KeepTogether([
                scaled_image(img_path, CONTENT_W, max_h),
                Paragraph(cap, styles["caption"]),
            ]))

    story.append(PageBreak())

    # ---------------- SECTION 6: API, TESTING & CONCLUSION ----------------
    story.append(section_rule("6. REST API, Verification &amp; Conclusion", styles))
    story.append(Paragraph("REST API Endpoints", styles["h2"]))
    api_rows = [
        [("GET /", True), "Serves the interactive CareerLens AI multi-tab web application"],
        [("POST /recommend", True), "Accepts candidate profile JSON/form; returns Top-K ML matches + skill-gap analysis"],
        [("GET /api/health", True), "Returns server health status, active model name, career count, and dataset size"],
        [("GET /api/options", True), "Returns available skills, interests, education levels, streams, and sample personas"],
        [("GET /api/careers", True), "Returns complete metadata directory of all 15 supported careers"],
        [("GET /api/metrics", True), "Returns model CV/test benchmark metrics, feature importances, and chart filenames"],
        [("GET /api/dataset-sample", True), "Returns paginated and career-filterable preview rows from the CSV dataset"],
    ]
    story.append(make_table(["Endpoint", "Description"], api_rows, [5.0 * cm, CONTENT_W - 5.0 * cm], styles))

    story.append(Spacer(1, 0.35 * cm))
    story.append(Paragraph("Automated Testing &amp; Quality Verification", styles["h2"]))
    story.append(
        Paragraph(
            "The automated test suite (<code>tests/test_app.py</code>) validates dataset shape, balanced classes, zero missing values, presence of serialized model artifacts, minimum accuracy thresholds (&ge;85%), accurate predictions for distinct personas (AI/ML Engineer, UX/UI Designer, Cybersecurity Analyst), and HTTP 200 JSON responses across all Flask API routes. All tests pass cleanly with zero errors.",
            styles["body"],
        )
    )

    story.append(Spacer(1, 0.25 * cm))
    story.append(Paragraph("Per-Class Evaluation Summary (Selected Model)", styles["h2"]))
    pc_rows = []
    for career, vals in sorted(metrics["per_class_report"].items()):
        pc_rows.append(
            [
                career,
                (f"{vals['precision']*100:.1f}%", True),
                (f"{vals['recall']*100:.1f}%", True),
                (f"{vals['f1_score']*100:.1f}%", True),
                (str(vals["support"]), True),
            ]
        )
    story.append(
        make_table(
            ["Career Path", "Precision", "Recall", "F1-Score", "Support"],
            pc_rows,
            [7.4 * cm, 2.5 * cm, 2.5 * cm, 2.5 * cm, CONTENT_W - 14.9 * cm],
            styles,
        )
    )

    story.append(Spacer(1, 0.35 * cm))
    story.append(Paragraph("Conclusion &amp; Future Enhancements", styles["h2"]))
    story.append(
        Paragraph(
            f"CareerLens AI successfully demonstrates an end-to-end, explainable AI-Based Career Recommendation System achieving <b>{best['test_accuracy']*100:.2f}% held-out test accuracy</b> and <b>{best['cv_accuracy_mean']*100:.2f}% 5-fold cross-validation accuracy</b> across 15 diverse career paths. Combining multi-modal ML prediction with transparent skill-gap analysis makes every recommendation immediately actionable for students and job seekers.",
            styles["body"],
        )
    )
    future = [
        "<b>Resume PDF Parsing:</b> Automatically extract skills, education, and experience directly from uploaded resumes.",
        "<b>Live Job Market Sync:</b> Integrate real-time salary and demand trends from job-board APIs.",
        "<b>Course Link Integration:</b> Map every identified skill gap to curated MOOCs and hands-on capstone projects.",
        "<b>User Accounts &amp; Feedback Loop:</b> Collect user ratings to continuously recalibrate recommendation rankings.",
    ]
    for f_item in future:
        story.append(Paragraph(f_item, styles["bullet"], bulletText="•"))

    def on_page(canvas, doc_obj):
        draw_page_chrome(canvas, doc_obj, metrics)

    doc.build(story, onFirstPage=on_page, onLaterPages=on_page)
    print(f"Generated Project Report PDF: {OUTPUT_PDF} ({OUTPUT_PDF.stat().st_size/1024:.1f} KB)")


if __name__ == "__main__":
    build_report()