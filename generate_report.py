"""
Generates the formal 7-page PDF Project Report (`Project_Report.pdf`)
for the AI Resume Analyzer and Job Recommendation System (Topic #9 — GenAI).
"""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path
from typing import List

from PIL import Image as PILImage
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY, TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import inch
from reportlab.platypus import (
    HRFlowable,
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
MODEL_DIR = BASE_DIR / "model"
ASSETS_DIR = BASE_DIR / "assets"
SHOTS_DIR = ASSETS_DIR / "screenshots"
OUTPUT_PDF = BASE_DIR / "Project_Report.pdf"

NAVY = colors.HexColor("#0F172A")
FOREST = colors.HexColor("#064E3B")
EMERALD = colors.HexColor("#047857")
SLATE = colors.HexColor("#475569")
LIGHT_BG = colors.HexColor("#F8FAFC")
SOFT_GREEN = colors.HexColor("#ECFDF5")
BORDER = colors.HexColor("#CBD5E1")
BLUE = colors.HexColor("#0284C7")


def scaled_image(path: Path, max_w: float, max_h: float) -> Image:
    with PILImage.open(path) as im:
        w_px, h_px = im.size
    ratio = min(max_w / w_px, max_h / h_px)
    return Image(str(path), width=w_px * ratio, height=h_px * ratio)


def build_styles():
    return {
        "h1": ParagraphStyle("h1", fontName="Helvetica-Bold", fontSize=14, textColor=FOREST, spaceBefore=10, spaceAfter=5, leading=17),
        "h2": ParagraphStyle("h2", fontName="Helvetica-Bold", fontSize=10.8, textColor=NAVY, spaceBefore=8, spaceAfter=3, leading=13.5),
        "body": ParagraphStyle("body", fontName="Helvetica", fontSize=9.2, textColor=colors.HexColor("#1E293B"), alignment=TA_JUSTIFY, spaceAfter=5.5, leading=13.4),
        "bullet": ParagraphStyle("bullet", fontName="Helvetica", fontSize=9.1, textColor=colors.HexColor("#1E293B"), leftIndent=14, spaceAfter=3.2, leading=12.8),
        "caption": ParagraphStyle("caption", fontName="Helvetica-Oblique", fontSize=8.2, textColor=SLATE, alignment=TA_CENTER, spaceBefore=2.5, spaceAfter=8, leading=10.8),
        "th": ParagraphStyle("th", fontName="Helvetica-Bold", fontSize=8.3, textColor=colors.white, alignment=TA_CENTER, leading=10.5),
        "td": ParagraphStyle("td", fontName="Helvetica", fontSize=8.1, textColor=NAVY, alignment=TA_LEFT, leading=10.5),
        "tdc": ParagraphStyle("tdc", fontName="Helvetica", fontSize=8.1, textColor=NAVY, alignment=TA_CENTER, leading=10.5),
    }


def make_table(data: List[List], col_widths: List[float], pad_v: float = 4.4) -> Table:
    tbl = Table(data, colWidths=col_widths, repeatRows=1)
    tbl.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), FOREST),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, LIGHT_BG]),
                ("GRID", (0, 0), (-1, -1), 0.45, BORDER),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("LEFTPADDING", (0, 0), (-1, -1), 6),
                ("RIGHTPADDING", (0, 0), (-1, -1), 6),
                ("TOPPADDING", (0, 0), (-1, -1), pad_v),
                ("BOTTOMPADDING", (0, 0), (-1, -1), pad_v),
            ]
        )
    )
    return tbl


def add_header_footer(canvas, doc):
    canvas.saveState()
    page_num = canvas.getPageNumber()
    w, h = A4
    if page_num > 1:
        canvas.setStrokeColor(BORDER)
        canvas.setLineWidth(0.5)
        canvas.line(0.62 * inch, h - 0.50 * inch, w - 0.62 * inch, h - 0.50 * inch)
        canvas.setFont("Helvetica-Bold", 7.8)
        canvas.setFillColor(FOREST)
        canvas.drawString(0.62 * inch, h - 0.43 * inch, "AI RESUME ANALYZER & JOB RECOMMENDATION SYSTEM")
        canvas.setFont("Helvetica", 7.8)
        canvas.setFillColor(SLATE)
        canvas.drawRightString(w - 0.62 * inch, h - 0.43 * inch, "AI Project Report  |  Topic #9 (GenAI)")

    canvas.setStrokeColor(BORDER)
    canvas.setLineWidth(0.5)
    canvas.line(0.62 * inch, 0.52 * inch, w - 0.62 * inch, 0.52 * inch)
    canvas.setFont("Helvetica", 7.8)
    canvas.setFillColor(SLATE)
    canvas.drawString(0.62 * inch, 0.36 * inch, "Developed with Google Antigravity  •  Python, pypdf, Scikit-learn, Plotly & Streamlit")
    canvas.drawRightString(w - 0.62 * inch, 0.36 * inch, f"Page {page_num}")
    canvas.restoreState()


def build_report() -> Path:
    with open(MODEL_DIR / "evaluation_metrics.json", "r", encoding="utf-8") as f:
        ev = json.load(f)
    s = ev["summary"]
    profiles = ev["profiles"]
    st = build_styles()

    doc = SimpleDocTemplate(
        str(OUTPUT_PDF),
        pagesize=A4,
        leftMargin=0.62 * inch,
        rightMargin=0.62 * inch,
        topMargin=0.68 * inch,
        bottomMargin=0.65 * inch,
        title="AI Resume Analyzer and Job Recommendation System - Project Report",
        author="Student Project Submission",
    )
    cw = A4[0] - 1.24 * inch
    story = []

    # ======================== PAGE 1: COVER ========================
    story.append(Spacer(1, 0.55 * inch))
    banner = Table(
        [
            [Paragraph("AI PROJECT SUBMISSION GUIDELINES  •  TOPIC #9  •  GENERATIVE AI", ParagraphStyle("b", fontName="Helvetica-Bold", fontSize=8.5, textColor=colors.HexColor("#A7F3D0"), alignment=TA_CENTER, leading=11))],
            [Paragraph("AI Resume Analyzer &amp;\nJob Recommendation System", ParagraphStyle("t", fontName="Helvetica-Bold", fontSize=25.5, textColor=colors.white, alignment=TA_CENTER, leading=32))],
            [Paragraph("An End-to-End NLP &amp; Streamlit Application for ATS Scoring, Skill-Gap Analysis, Hybrid Job Matching, 30-Day Upskilling Roadmaps, and Optional Generative AI Resume Critique", ParagraphStyle("s", fontName="Helvetica", fontSize=10.1, textColor=colors.HexColor("#D1FAE5"), alignment=TA_CENTER, leading=14.5))],
        ],
        colWidths=[cw],
    )
    banner.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), FOREST),
                ("TOPPADDING", (0, 0), (0, 0), 28),
                ("BOTTOMPADDING", (0, 0), (0, 0), 8),
                ("TOPPADDING", (0, 1), (0, 1), 6),
                ("BOTTOMPADDING", (0, 1), (0, 1), 12),
                ("TOPPADDING", (0, 2), (0, 2), 4),
                ("BOTTOMPADDING", (0, 2), (0, 2), 30),
                ("LEFTPADDING", (0, 0), (-1, -1), 24),
                ("RIGHTPADDING", (0, 0), (-1, -1), 24),
            ]
        )
    )
    story.append(banner)
    story.append(Spacer(1, 0.35 * inch))

    kpi = Table(
        [
            [
                Paragraph(f"<b>{s['top_1_domain_accuracy_pct']:.1f}%</b>", ParagraphStyle("k1", fontName="Helvetica-Bold", fontSize=16, textColor=EMERALD, alignment=TA_CENTER)),
                Paragraph(f"<b>{s['avg_ats_score']:.1f}</b>", ParagraphStyle("k2", fontName="Helvetica-Bold", fontSize=16, textColor=FOREST, alignment=TA_CENTER)),
                Paragraph(f"<b>{s['total_jobs']}</b>", ParagraphStyle("k3", fontName="Helvetica-Bold", fontSize=16, textColor=BLUE, alignment=TA_CENTER)),
                Paragraph(f"<b>{s['avg_latency_ms']:.1f} ms</b>", ParagraphStyle("k4", fontName="Helvetica-Bold", fontSize=15, textColor=NAVY, alignment=TA_CENTER)),
            ],
            [
                Paragraph("Top-1 Domain Accuracy", st["caption"]),
                Paragraph("Avg ATS Score (/100)", st["caption"]),
                Paragraph("Job Postings Catalog", st["caption"]),
                Paragraph("Avg Match Latency", st["caption"]),
            ],
        ],
        colWidths=[cw / 4] * 4,
    )
    kpi.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), SOFT_GREEN),
                ("BOX", (0, 0), (-1, -1), 0.75, EMERALD),
                ("INNERGRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#A7F3D0")),
                ("TOPPADDING", (0, 0), (-1, 0), 12),
                ("BOTTOMPADDING", (0, 0), (-1, 0), 4),
                ("BOTTOMPADDING", (0, 1), (-1, 1), 8),
            ]
        )
    )
    story.append(kpi)
    story.append(Spacer(1, 0.42 * inch))

    meta_rows = [
        [Paragraph("<b>Project Detail</b>", st["th"]), Paragraph("<b>Information</b>", st["th"])],
        [Paragraph("<b>Selected Topic</b>", st["td"]), Paragraph("Topic #9 — GenAI: AI Resume Analyzer and Job Recommendation System", st["td"])],
        [Paragraph("<b>Domain / Category</b>", st["td"]), Paragraph("Generative AI / NLP / Recommender Systems", st["td"])],
        [Paragraph("<b>Development Approach</b>", st["td"]), Paragraph("Approach 2: Google Antigravity", st["td"])],
        [Paragraph("<b>Core Technologies</b>", st["td"]), Paragraph("Python, pypdf, Scikit-learn (TF-IDF), Pandas, NumPy, Plotly, Streamlit, Gemini / OpenAI (Optional)", st["td"])],
        [Paragraph("<b>Mandatory Deliverables</b>", st["td"]), Paragraph("app.py / analyzer_engine.py, jobs_dataset.csv, requirements.txt, Project_Report.pdf", st["td"])],
        [Paragraph("<b>Submission Date</b>", st["td"]), Paragraph(date.today().strftime("%B %d, %Y"), st["td"])],
        [Paragraph("<b>Student Name / Roll No.</b>", st["td"]), Paragraph("[Enter Your Name]  /  [Enter Roll Number]", st["td"])],
        [Paragraph("<b>GitHub Repository URL</b>", st["td"]), Paragraph("[Paste Your Public GitHub Repository Link Here]", st["td"])],
    ]
    story.append(make_table(meta_rows, [2.1 * inch, cw - 2.1 * inch], pad_v=5.5))
    story.append(Spacer(1, 0.50 * inch))
    story.append(Paragraph("<i>Note: Replace the bracketed placeholders above with your personal details and public GitHub URL before submission.</i>", st["caption"]))
    story.append(PageBreak())

    # ======================== PAGE 2: OVERVIEW & ARCHITECTURE ========================
    story.append(Paragraph("1. Project Overview &amp; Problem Statement", st["h1"]))
    story.append(HRFlowable(width="100%", thickness=1, color=EMERALD, spaceAfter=5))
    story.append(
        Paragraph(
            "Job seekers frequently submit resumes that are filtered out by Applicant Tracking Systems (ATS) due to missing "
            "keywords, weak impact metrics, or unclear section formatting. At the same time, manually comparing a resume "
            "against dozens of job descriptions to identify the strongest matches and skill gaps is slow and error-prone.",
            st["body"],
        )
    )
    story.append(
        Paragraph(
            "The <b>AI Resume Analyzer &amp; Job Recommendation System</b> automates this entire workflow. Users upload a "
            "PDF/TXT resume (or test 3 built-in sample profiles), receive a transparent 0–100 ATS Readiness Score across "
            "5 evaluation pillars, inspect categorized technical skills, browse ranked job recommendations from "
            "<b>jobs_dataset.csv</b> (35 roles), compare against any pasted Job Description, and get a prioritized "
            "<b>30-Day Upskilling Roadmap</b>—with optional Gemini / OpenAI deep resume critique.",
            st["body"],
        )
    )

    story.append(Paragraph("Key Objectives", st["h2"]))
    for obj in [
        "Parse PDF, TXT, and pasted resumes to detect contact info, links, sections, action verbs, and quantified impact metrics.",
        "Extract 80+ technical, AI/ML, data, cloud, web, and soft skills across 6 structured taxonomy categories.",
        "Score resume readiness transparently using a 5-pillar 100-point ATS rubric with actionable improvement tips.",
        "Match candidates to 35 realistic job roles via hybrid scoring: 0.52 Skill Overlap + 0.36 TF-IDF Cosine + 0.12 Experience Fit.",
        "Provide custom JD skill-gap analysis, 30-day upskilling roadmaps, CSV export, and optional Gemini/OpenAI bullet rewrites.",
    ]:
        story.append(Paragraph(f"•  {obj}", st["bullet"]))

    story.append(Paragraph("2. System Architecture &amp; Hybrid Matching Methodology", st["h1"]))
    story.append(HRFlowable(width="100%", thickness=1, color=EMERALD, spaceAfter=5))
    story.append(
        Paragraph(
            "Incoming resumes are parsed using <i>pypdf</i> and analyzed with regex + taxonomy matching to compute the "
            "5-pillar ATS score: <b>Section Completeness (25)</b>, <b>Skills Breadth (25)</b>, <b>Quantified Impact (20)</b>, "
            "<b>Action Verbs (15)</b>, and <b>Contact &amp; Length (15)</b>. For job recommendation, every job posting's "
            "skills and description are vectorized with TF-IDF (1–2 grams, sublinear TF) and combined with required/preferred "
            "skill overlap and experience alignment.",
            st["body"],
        )
    )
    arch = ASSETS_DIR / "architecture_diagram.png"
    if arch.exists():
        story.append(scaled_image(arch, cw, 2.35 * inch))
        story.append(Paragraph("Figure 1: End-to-end Resume Analysis, ATS Scoring &amp; Hybrid Job Recommendation architecture.", st["caption"]))

    story.append(Paragraph("Dataset Overview (jobs_dataset.csv)", st["h2"]))
    story.append(
        Paragraph(
            f"The mandatory dataset file <b>jobs_dataset.csv</b> contains <b>{s['total_jobs']}</b> curated tech postings "
            f"spanning <b>{s['total_domains']} domains</b> (AI/ML, Data Science, Data Analytics, Data Engineering, Software Eng, "
            "Cloud/DevOps, Cybersecurity, Mobile Dev, Product, and Design) with required skills, preferred skills, salary range, "
            "work mode, and experience level.",
            st["body"],
        )
    )
    story.append(PageBreak())

    # ======================== PAGE 3: EVALUATION & DATASET CHARTS ========================
    story.append(Paragraph("3. Dataset Analysis &amp; Recommender Benchmark", st["h1"]))
    story.append(HRFlowable(width="100%", thickness=1, color=EMERALD, spaceAfter=5))
    story.append(
        Paragraph(
            f"Testing the analyzer and recommender across three distinct sample resumes (AI/ML, Full-Stack, and Cloud/DevOps) "
            f"achieved <b>{s['top_1_domain_accuracy_pct']:.1f}% Top-1 Domain Accuracy</b>, "
            f"<b>{s['top_3_precision_pct']:.1f}% Top-3 Precision</b>, an average ATS score of "
            f"<b>{s['avg_ats_score']:.1f} / 100</b>, and average matching latency of <b>{s['avg_latency_ms']:.2f} ms</b>.",
            st["body"],
        )
    )

    p_rows = [[
        Paragraph("<b>Sample Resume</b>", st["th"]),
        Paragraph("<b>ATS Score</b>", st["th"]),
        Paragraph("<b>Skills</b>", st["th"]),
        Paragraph("<b>Top-1 Recommended Job</b>", st["th"]),
        Paragraph("<b>Domain</b>", st["th"]),
        Paragraph("<b>Match %</b>", st["th"]),
    ]]
    for p in profiles:
        p_rows.append([
            Paragraph(p["label"], st["td"]),
            Paragraph(f"{p['ats_score']:.1f} ({p['ats_grade']})", st["tdc"]),
            Paragraph(str(p["skills_count"]), st["tdc"]),
            Paragraph(p["top_1_title"], st["td"]),
            Paragraph(p["top_1_domain"], st["tdc"]),
            Paragraph(f"<b>{p['top_1_score']:.1f}%</b>", st["tdc"]),
        ])
    story.append(make_table(p_rows, [1.22 * inch, 0.85 * inch, 0.50 * inch, cw - 4.17 * inch, 0.90 * inch, 0.70 * inch], pad_v=4.6))
    story.append(Spacer(1, 0.1 * inch))

    jo = ASSETS_DIR / "jobs_overview.png"
    if jo.exists():
        story.append(scaled_image(jo, cw, 2.55 * inch))
        story.append(Paragraph("Figure 2: Distribution of jobs_dataset.csv postings by domain (left) and experience level (right).", st["caption"]))

    srb = ASSETS_DIR / "sample_resume_benchmark.png"
    if srb.exists():
        story.append(scaled_image(srb, cw, 2.50 * inch))
        story.append(Paragraph("Figure 3: ATS scores, Top-1 match scores, and extracted skills across the three sample resumes.", st["caption"]))
    story.append(PageBreak())

    # ======================== PAGE 4: TOP MATCHES + ENGINE MODES ========================
    story.append(Paragraph("4. Top Matches Case Study &amp; Dual AI Engine", st["h1"]))
    story.append(HRFlowable(width="100%", thickness=1, color=EMERALD, spaceAfter=5))
    story.append(
        Paragraph(
            "For the primary AI / ML &amp; GenAI sample resume (<i>data_ml_resume.pdf</i>), the hybrid recommender accurately "
            "prioritized Machine Learning, RAG, and Data Science roles at the top of the ranking while surfacing exact missing "
            "skills such as Docker, LangChain, or Vector Databases to guide focused upskilling.",
            st["body"],
        )
    )
    tm = ASSETS_DIR / "top_matches_ml.png"
    if tm.exists():
        story.append(scaled_image(tm, cw * 0.94, 2.85 * inch))
        story.append(Paragraph("Figure 4: Top-5 recommended jobs for the AI / ML sample resume based on hybrid match score.", st["caption"]))

    story.append(Spacer(1, 0.14 * inch))
    story.append(Paragraph("5-Pillar ATS Scoring Rubric", st["h2"]))
    rub_rows = [
        [Paragraph("<b>Scoring Pillar</b>", st["th"]), Paragraph("<b>Max Pts</b>", st["th"]), Paragraph("<b>Evaluation Criteria</b>", st["th"])],
        [Paragraph("Section Completeness", st["td"]), Paragraph("25", st["tdc"]), Paragraph("Presence of Summary, Skills, Experience, Projects, Education, Certifications", st["td"])],
        [Paragraph("Skills Breadth", st["td"]), Paragraph("25", st["tdc"]), Paragraph("Recognized technical &amp; soft skills across 80+ taxonomy entries", st["td"])],
        [Paragraph("Quantified Impact", st["td"]), Paragraph("20", st["tdc"]), Paragraph("Measurable numbers (%, user counts, time saved, revenue, records)", st["td"])],
        [Paragraph("Action Verbs", st["td"]), Paragraph("15", st["tdc"]), Paragraph("Impactful verbs (Built, Engineered, Optimized, Automated, Deployed)", st["td"])],
        [Paragraph("Contact &amp; Length", st["td"]), Paragraph("15", st["tdc"]), Paragraph("Email, phone, LinkedIn, GitHub, and balanced 180–950 word count", st["td"])],
    ]
    story.append(make_table(rub_rows, [1.65 * inch, 0.72 * inch, cw - 2.37 * inch], pad_v=4.6))

    story.append(Spacer(1, 0.14 * inch))
    story.append(Paragraph("Dual Critique Engine Modes", st["h2"]))
    cmp_rows = [
        [Paragraph("<b>Mode</b>", st["th"]), Paragraph("<b>API Key</b>", st["th"]), Paragraph("<b>Capabilities</b>", st["th"])],
        [Paragraph("<b>Local AI Rubric</b>", st["td"]), Paragraph("No (Offline)", st["tdc"]), Paragraph("Instant ATS scoring, skill-gap chips, prioritized fixes, 30-day roadmap", st["td"])],
        [Paragraph("<b>Google Gemini / OpenAI</b>", st["td"]), Paragraph("Optional", st["tdc"]), Paragraph("Personalized bullet rewrites &amp; tailored 3-sentence cover-letter opener", st["td"])],
    ]
    story.append(make_table(cmp_rows, [1.75 * inch, 1.05 * inch, cw - 2.80 * inch], pad_v=4.6))
    story.append(PageBreak())

    # ======================== PAGES 5–6: UI SCREENSHOTS ========================
    story.append(Paragraph("5. Working Application UI &amp; Output Screenshots", st["h1"]))
    story.append(HRFlowable(width="100%", thickness=1, color=EMERALD, spaceAfter=5))
    story.append(
        Paragraph(
            "The Streamlit web application was executed locally and tested across all four interactive tabs. "
            "Below are live screenshots captured directly from the running application.",
            st["body"],
        )
    )

    shots = [
        ("ss_01_analyzer.png", "Screenshot 1 — Analyze &amp; ATS Tab (Modern Studio UI)", "Redesigned native Streamlit 1.68 interface with a dark slate contrast sidebar, Upload/Sample/Paste/Created selector, one-click PDF &amp; TXT download buttons, ATS Readiness Gauge, 5-pillar score breakdown, and categorized skill badges."),
        ("ss_05_create_resume.png", "Screenshot 2 — Create Resume Studio Tab", "Built-in interactive resume creator with 3 selectable PDF templates (Modern Emerald, Executive Navy, Minimal Slate), auto-draft summary helper, live ATS score, live preview, PDF/Markdown/TXT download, and one-click send to Analyzer."),
        ("ss_02_recommendations.png", "Screenshot 3 — Job Matches Tab", "Ranked job recommendations with hybrid Match % bar chart, role cards with salary/work-mode badges, matched &amp; missing skill badges, and CSV/JSON report export."),
        ("ss_03_jd_matcher.png", "Screenshot 4 — JD Matcher &amp; 30-Day Roadmap Tab", "Compares your active resume against any pasted Job Description to compute Match %, highlight keyword gaps, and generate a tailored 30-day upskilling plan."),
        ("ss_04_dataset_arch.png", "Screenshot 5 — Dataset &amp; Architecture Tab", "Displays the end-to-end architecture diagram, recommender benchmark metrics, filterable 35-role jobs_dataset.csv table, and sample resume PDF downloads."),
    ]
    for idx, (fname, title, cap) in enumerate(shots):
        p = SHOTS_DIR / fname
        if p.exists():
            max_h = 2.08 * inch if idx == 4 else 3.65 * inch
            story.append(KeepTogether([
                Paragraph(title, st["h2"]),
                scaled_image(p, cw, max_h),
                Paragraph(cap, st["caption"]),
                Spacer(1, 0.04 * inch),
            ]))
        if idx in (1, 3):
            story.append(PageBreak())

    # ======================== PAGE 7: CONCLUSION & CHECKLIST ========================
    story.append(Paragraph("6. Conclusion &amp; Future Enhancements", st["h1"]))
    story.append(HRFlowable(width="100%", thickness=1, color=EMERALD, spaceAfter=5))
    story.append(
        Paragraph(
            f"The <b>AI Resume Analyzer &amp; Job Recommendation System</b> delivers a practical, accurate, and visually "
            f"polished GenAI application for Topic #9 of the submission guidelines. With <b>{s['top_1_domain_accuracy_pct']:.1f}% "
            f"Top-1 Domain Accuracy</b>, <b>{s['top_3_precision_pct']:.1f}% Top-3 Precision</b>, and <b>{s['avg_latency_ms']:.2f} ms</b> "
            "matching speed—running fully offline without any mandatory API key while supporting optional Gemini/OpenAI "
            "critique—it empowers candidates to improve ATS readiness and target the right roles confidently.",
            st["body"],
        )
    )
    story.append(Paragraph("Future Enhancements", st["h2"]))
    for enh in [
        "Integrate live job board APIs to pull real-time openings matched to the user's location and salary goals.",
        "Add dense sentence-transformer embeddings for deeper semantic matching across synonymized job titles.",
        "Include DOCX resume upload support and downloadable AI-rewritten ATS-friendly resume PDFs.",
        "Add interview preparation question generation tailored to each matched role's missing skills.",
        "Deploy publicly on Streamlit Community Cloud linked directly from the GitHub repository.",
    ]:
        story.append(Paragraph(f"•  {enh}", st["bullet"]))

    story.append(Spacer(1, 0.14 * inch))
    story.append(Paragraph("7. Final Submission Checklist (Per Guidelines)", st["h1"]))
    story.append(HRFlowable(width="100%", thickness=1, color=EMERALD, spaceAfter=5))
    chk_rows = [
        [Paragraph("<b>Requirement</b>", st["th"]), Paragraph("<b>File / Artifact</b>", st["th"]), Paragraph("<b>Status</b>", st["th"])],
        [Paragraph("1. Complete Source Code", st["td"]), Paragraph("app.py, resume_builder.py, analyzer_engine.py, evaluate_recommender.py, generate_dataset.py", st["td"]), Paragraph("<b>✔ Complete</b>", st["tdc"])],
        [Paragraph("2. Dataset File (.csv)", st["td"]), Paragraph("jobs_dataset.csv (35 job roles) + 3 sample resumes in sample_resumes/", st["td"]), Paragraph("<b>✔ Complete</b>", st["tdc"])],
        [Paragraph("3. Requirements File", st["td"]), Paragraph("requirements.txt (all Python dependencies)", st["td"]), Paragraph("<b>✔ Complete</b>", st["tdc"])],
        [Paragraph("4. Project Report PDF", st["td"]), Paragraph("Project_Report.pdf (overview, metrics, charts &amp; live UI screenshots)", st["td"]), Paragraph("<b>✔ Complete</b>", st["tdc"])],
        [Paragraph("5. Working &amp; Tested App", st["td"]), Paragraph("Streamlit app verified locally (streamlit run app.py)", st["td"]), Paragraph("<b>✔ Complete</b>", st["tdc"])],
        [Paragraph("6. Public GitHub Repository", st["td"]), Paragraph("Upload project folder to GitHub &amp; set visibility to Public", st["td"]), Paragraph("<b>Pending Upload</b>", st["tdc"])],
    ]
    chk_tbl = make_table(chk_rows, [1.85 * inch, cw - 3.05 * inch, 1.20 * inch], pad_v=3.4)
    story.append(chk_tbl)

    story.append(Spacer(1, 0.08 * inch))
    story.append(Paragraph("How to Run Locally", st["h2"]))
    cmd_box = Table(
        [[Paragraph(
            "<font name='Courier' size='8.4'>"
            "1. pip install -r requirements.txt<br/>"
            "2. python evaluate_recommender.py  # optional: benchmarks &amp; refreshes charts<br/>"
            "3. streamlit run app.py            # launches web app at http://localhost:8501"
            "</font>",
            ParagraphStyle("c", fontName="Courier", fontSize=8.4, textColor=NAVY, leading=13),
        )]],
        colWidths=[cw],
    )
    cmd_box.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), LIGHT_BG),
        ("BOX", (0, 0), (-1, -1), 0.7, BORDER),
        ("LEFTPADDING", (0, 0), (-1, -1), 12),
        ("RIGHTPADDING", (0, 0), (-1, -1), 12),
        ("TOPPADDING", (0, 0), (-1, -1), 9),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 9),
    ]))
    story.append(cmd_box)

    doc.build(story, onFirstPage=add_header_footer, onLaterPages=add_header_footer)
    return OUTPUT_PDF


if __name__ == "__main__":
    out = build_report()
    print(f"Project report created: {out} ({out.stat().st_size / 1024:.1f} KB)")
