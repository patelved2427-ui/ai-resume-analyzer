"""
AI Resume Analyzer and Job Recommendation System — Streamlit Studio App.

Topic #9 from AI Project Submission Guidelines:
  GenAI: AI Resume Analyzer and Job Recommendation System

Capabilities:
  - Upload resume (PDF / TXT), paste text, or pick from 3 built-in sample resumes
  - Create resume inside the interactive Resume Builder Studio with 3 PDF templates
    (Modern Emerald, Executive Navy, Minimal Slate), live preview & auto-draft summary
  - Download active or created resume as PDF, Markdown, or TXT
  - Transparent 5-pillar 0–100 ATS readiness scoring & skill taxonomy extraction
  - Hybrid job recommendations across 35 tech/AI/data roles (`jobs_dataset.csv`)
  - Custom Job Description (JD) matcher & 30-day upskilling roadmap
  - Optional Google Gemini / OpenAI deep resume critique & bullet rewrites
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from analyzer_engine import (
    analyze_resume,
    extract_text_from_pdf_bytes,
    extract_text_from_pdf_path,
    generate_llm_critique,
    match_custom_jd,
    recommend_jobs,
)
from evaluate_recommender import run_evaluation
from generate_dataset import JOBS_CSV, SAMPLE_DIR, generate_all
from resume_builder import (
    TEMPLATES,
    auto_draft_summary,
    build_resume_markdown,
    build_resume_pdf_bytes,
    build_resume_plain_text,
    plain_text_to_pdf_bytes,
)

BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "model"
ASSETS_DIR = BASE_DIR / "assets"

st.set_page_config(
    page_title="AI Resume Studio — Analyzer & Job Recommender",
    page_icon=":material/work:",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# Default State Initialization
# ---------------------------------------------------------------------------
DEFAULT_BUILDER: Dict[str, str] = {
    "name": "Aarav Sharma",
    "headline": "Machine Learning & Generative AI Engineer",
    "email": "aarav.sharma@email.com",
    "phone": "+91-9876543210",
    "location": "Bengaluru, India",
    "linkedin": "linkedin.com/in/aaravsharma",
    "github": "github.com/aaravsharma",
    "years_exp": "1.5",
    "summary": (
        "Results-driven Machine Learning & Generative AI Engineer with 1.5 years of hands-on "
        "experience building supervised ML pipelines, Hybrid RAG document assistants, and "
        "interactive analytics dashboards using Python, Scikit-learn, SQL, and Streamlit."
    ),
    "skills": (
        "Python, SQL, Machine Learning, Generative AI, RAG, NLP, Scikit-learn, Pandas, "
        "NumPy, Plotly, Streamlit, FastAPI, Docker, Git, REST API, Statistics"
    ),
    "experience": (
        "Machine Learning Intern — DataPulse Labs (Jun 2025 – Present)\n"
        "- Built a customer churn classification pipeline using Scikit-learn and Pandas, improving F1-score by 14% across 25,000+ records.\n"
        "- Engineered a PDF Question Answering chatbot using Hybrid RAG (TF-IDF + BM25), reducing document lookup time by 45%.\n"
        "- Automated weekly KPI dashboards in Plotly and SQL, saving analysts 8 hours per week."
    ),
    "projects": (
        "Student Performance Prediction System — Python, Scikit-learn, Streamlit\n"
        "- Benchmarked 4 regression models achieving R² = 0.84 and MAE = 3.82 marks with risk alerts and recommendations.\n"
        "AI Resume Analyzer & Job Recommender — Python, pypdf, NLP\n"
        "- Developed ATS scoring, skill-gap detection, and hybrid job matching across 35+ technology roles."
    ),
    "education": "B.Tech in Computer Science & Engineering — 2025 | CGPA: 8.6 / 10",
    "certifications": (
        "- Machine Learning Specialization (Coursera)\n"
        "- Google Cloud Generative AI Fundamentals"
    ),
}

DEFAULT_JD = (
    "We are hiring a Generative AI / Machine Learning Engineer to build production RAG pipelines, "
    "chatbots, and predictive analytics services.\n"
    "Required Skills: Python, Machine Learning, Generative AI, RAG, LLM, LangChain, NLP, SQL, FastAPI, Docker, Git.\n"
    "Preferred Skills: AWS, Vector Database, PyTorch, Streamlit, CI/CD, Prompt Engineering."
)

SAMPLE_OPTIONS: Dict[str, str] = {
    "AI / ML & GenAI (Aarav)": "data_ml_resume.pdf",
    "Full-Stack Dev (Priya)": "fullstack_resume.pdf",
    "Cloud / DevOps (Rohan)": "cloud_devops_resume.pdf",
}

if "builder_data" not in st.session_state:
    st.session_state.builder_data = dict(DEFAULT_BUILDER)
if "active_created_resume" not in st.session_state:
    st.session_state.active_created_resume = None
if "builder_template" not in st.session_state:
    st.session_state.builder_template = "Modern Emerald"
if "input_source" not in st.session_state:
    st.session_state.input_source = "Sample"


# ---------------------------------------------------------------------------
# Cached Data Loader
# ---------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def load_assets():
    if not JOBS_CSV.exists() or not (SAMPLE_DIR / "data_ml_resume.pdf").exists():
        generate_all()
    if not (MODEL_DIR / "evaluation_metrics.json").exists():
        eval_data = run_evaluation()
    else:
        with open(MODEL_DIR / "evaluation_metrics.json", "r", encoding="utf-8") as f:
            eval_data = json.load(f)
    jobs_df = pd.read_csv(JOBS_CSV)
    return jobs_df, eval_data


def make_gauge(score: float, title: str, bar_color: str) -> go.Figure:
    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=score,
            number={"suffix": " / 100", "font": {"size": 26, "color": "#0F172A"}},
            title={"text": title, "font": {"size": 14, "color": "#475569"}},
            gauge={
                "axis": {"range": [0, 100], "tickwidth": 1, "tickcolor": "#94A3B8"},
                "bar": {"color": bar_color, "thickness": 0.28},
                "bgcolor": "#F4F6F8",
                "borderwidth": 0,
                "steps": [
                    {"range": [0, 50], "color": "#FEE2E2"},
                    {"range": [50, 72], "color": "#FEF3C7"},
                    {"range": [72, 86], "color": "#CCFBF1"},
                    {"range": [86, 100], "color": "#DCFCE7"},
                ],
            },
        )
    )
    fig.update_layout(
        height=245,
        margin=dict(l=36, r=40, t=42, b=8),
        paper_bgcolor="rgba(0,0,0,0)",
    )
    return fig


def skill_badges(items: List[str], color: str = "green") -> None:
    if not items:
        st.caption("None detected.")
        return
    markup = " ".join(f":{color}-badge[{s.title()}]" for s in items)
    st.markdown(markup)


def safe_filename(name: str, ext: str) -> str:
    clean = "".join(ch if ch.isalnum() or ch in ("_", "-") else "_" for ch in name.strip()).strip("_")
    return f"{clean or 'resume'}.{ext}"


jobs_df, eval_data = load_assets()
eval_sum = eval_data["summary"]

# ---------------------------------------------------------------------------
# Sidebar — Dark Slate Control Panel (Upload / Download / Filters / AI)
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown("## :material/work: AI Resume Studio")
    st.caption("Upload, create, download, analyze, and match resumes to jobs.")

    source_options = ["Sample", "Upload", "Paste", "Created"]
    if st.session_state.active_created_resume is None:
        source_options = ["Sample", "Upload", "Paste"]
    if st.session_state.input_source not in source_options:
        st.session_state.input_source = "Sample"

    input_source = st.segmented_control(
        "Resume source",
        options=source_options,
        default=st.session_state.input_source,
        key="src_ctrl",
    )
    if input_source:
        st.session_state.input_source = input_source
    active_source = st.session_state.input_source

    resume_name = "data_ml_resume.pdf"
    resume_text = ""
    active_pdf_bytes: bytes | None = None

    if active_source == "Sample":
        chosen = st.selectbox("Sample profile", list(SAMPLE_OPTIONS.keys()))
        fname = SAMPLE_OPTIONS[chosen]
        sample_path = SAMPLE_DIR / fname
        resume_name = fname
        resume_text = extract_text_from_pdf_path(sample_path)
        active_pdf_bytes = sample_path.read_bytes()
    elif active_source == "Upload":
        uploaded = st.file_uploader("Upload resume (PDF or TXT)", type=["pdf", "txt"])
        if uploaded is not None:
            raw_bytes = uploaded.getvalue()
            resume_name = uploaded.name
            if uploaded.name.lower().endswith(".pdf"):
                resume_text = extract_text_from_pdf_bytes(raw_bytes)
                active_pdf_bytes = raw_bytes
            else:
                resume_text = raw_bytes.decode("utf-8", errors="ignore")
                active_pdf_bytes = plain_text_to_pdf_bytes(
                    Path(uploaded.name).stem, resume_text, st.session_state.builder_template
                )
        else:
            st.caption("No file uploaded yet — showing default sample resume.")
            sample_path = SAMPLE_DIR / "data_ml_resume.pdf"
            resume_name = sample_path.name
            resume_text = extract_text_from_pdf_path(sample_path)
            active_pdf_bytes = sample_path.read_bytes()
    elif active_source == "Paste":
        pasted = st.text_area(
            "Paste resume text",
            height=150,
            placeholder="Paste your resume text here...",
        )
        if pasted.strip():
            resume_name = "pasted_resume.txt"
            resume_text = pasted.strip()
            active_pdf_bytes = plain_text_to_pdf_bytes(
                "Candidate Resume", resume_text, st.session_state.builder_template
            )
        else:
            sample_path = SAMPLE_DIR / "data_ml_resume.pdf"
            resume_name = sample_path.name
            resume_text = extract_text_from_pdf_path(sample_path)
            active_pdf_bytes = sample_path.read_bytes()
    else:
        created = st.session_state.active_created_resume
        resume_name = created["filename"]
        resume_text = created["text"]
        active_pdf_bytes = created["pdf_bytes"]
        st.success(f"Active: {resume_name}", icon=":material/check_circle:")

    st.markdown("### :material/download: Download active resume")
    dl_stem = Path(resume_name).stem
    if active_pdf_bytes:
        st.download_button(
            "Download resume PDF",
            data=active_pdf_bytes,
            file_name=safe_filename(dl_stem, "pdf"),
            mime="application/pdf",
            icon=":material/picture_as_pdf:",
            type="primary",
            width="stretch",
            key="sb_dl_pdf",
        )
    st.download_button(
        "Download resume TXT",
        data=resume_text.encode("utf-8"),
        file_name=safe_filename(dl_stem, "txt"),
        mime="text/plain",
        icon=":material/description:",
        width="stretch",
        key="sb_dl_txt",
    )

    st.markdown("### :material/tune: Job filters")
    top_k_jobs = st.slider("Recommended roles", 3, 12, 6, 1)
    work_modes = st.pills(
        "Work mode",
        options=["Remote", "Hybrid", "Onsite"],
        default=["Remote", "Hybrid", "Onsite"],
        selection_mode="multi",
    )
    exp_levels = st.pills(
        "Experience level",
        options=["Entry (0-2 yrs)", "Mid (2-4 yrs)", "Senior (4+ yrs)"],
        default=["Entry (0-2 yrs)", "Mid (2-4 yrs)", "Senior (4+ yrs)"],
        selection_mode="multi",
    )

    st.markdown("### :material/auto_awesome: AI critique engine")
    llm_mode = st.selectbox(
        "Select critique engine",
        ["Local AI rubric (no key)", "Google Gemini (API key)", "OpenAI GPT-4o-mini (API key)"],
    )
    api_key = ""
    if llm_mode != "Local AI rubric (no key)":
        api_key = st.text_input(
            "API key",
            type="password",
            placeholder="Paste Gemini or OpenAI key",
        )

# Run analysis & hybrid job matching
analysis = analyze_resume(resume_name, resume_text)
top_jobs, match_latency_ms = recommend_jobs(
    analysis,
    jobs_df,
    top_k=top_k_jobs,
    work_mode_filter=work_modes if work_modes else None,
    exp_filter=exp_levels if exp_levels else None,
)

# ---------------------------------------------------------------------------
# Clean Modern Header & Action Bar
# ---------------------------------------------------------------------------
hdr_left, hdr_right = st.columns([3.4, 1.3], vertical_alignment="center")
with hdr_left:
    st.title("AI resume studio & job recommender", icon=":material/work:")
    st.caption(
        "GenAI Topic #9 · Upload, create, or download ATS-ready resumes, inspect skill gaps, "
        "and match to 35+ technology roles with hybrid NLP."
    )
with hdr_right:
    with st.container(horizontal=True, horizontal_alignment="right"):
        st.badge("Google Antigravity", icon=":material/verified:", color="green")
        st.badge(f"Source: {active_source}", icon=":material/description:", color="blue")

# Top KPI Cards (Native bordered metrics — equal height & clean hierarchy)
k1, k2, k3, k4 = st.columns(4)
with k1:
    st.metric(
        "ATS readiness score",
        f"{analysis.ats_score:.1f} / 100",
        delta=f"Grade {analysis.ats_grade}",
        border=True,
    )
with k2:
    st.metric(
        "Skills extracted",
        f"{len(analysis.skills)}",
        delta=f"{len(analysis.skills_by_category)} categories",
        border=True,
    )
with k3:
    best_pct = f"{top_jobs[0].match_score:.1f}%" if top_jobs else "N/A"
    best_title = top_jobs[0].domain if top_jobs else "No match"
    st.metric(
        "Top job match",
        best_pct,
        delta=best_title,
        border=True,
    )
with k4:
    st.metric(
        "Jobs catalog",
        f"{len(jobs_df)} roles",
        delta=f"{match_latency_ms:.0f} ms scan",
        border=True,
    )

st.space("small")

# ---------------------------------------------------------------------------
# Main Navigation Tabs (5 crisp tabs including Create Resume Studio!)
# ---------------------------------------------------------------------------
tab_analyze, tab_create, tab_jobs, tab_jd, tab_data = st.tabs(
    [
        "Analyze & ATS",
        "Create resume",
        "Job matches",
        "JD matcher",
        "Dataset & architecture",
    ],
    default="Analyze & ATS",
)

# ====================== TAB 1: ANALYZE & ATS ===============================
with tab_analyze:
    # Quick Resume Upload / Download Toolbar right on main screen too!
    with st.container(border=True):
        tb1, tb2, tb3 = st.columns([2.4, 1.3, 1.3], vertical_alignment="center")
        with tb1:
            st.markdown(f"**Active file:** `{analysis.source_name}` · {analysis.word_count} words · est. {analysis.estimated_years:.1f} yrs exp")
        with tb2:
            if active_pdf_bytes:
                st.download_button(
                    "Download PDF",
                    data=active_pdf_bytes,
                    file_name=safe_filename(Path(analysis.source_name).stem, "pdf"),
                    mime="application/pdf",
                    icon=":material/download:",
                    width="stretch",
                    key="main_dl_pdf",
                )
        with tb3:
            st.download_button(
                "Download TXT",
                data=analysis.raw_text.encode("utf-8"),
                file_name=safe_filename(Path(analysis.source_name).stem, "txt"),
                mime="text/plain",
                icon=":material/article:",
                width="stretch",
                key="main_dl_txt",
            )

    left, right = st.columns([1.0, 1.2], gap="medium")

    with left:
        with st.container(border=True):
            g_col = "#047857" if analysis.ats_score >= 75 else ("#D97706" if analysis.ats_score >= 55 else "#DC2626")
            st.plotly_chart(
                make_gauge(analysis.ats_score, "ATS readiness score", g_col),
                width="stretch",
                alt=f"ATS readiness score gauge showing {analysis.ats_score:.1f} out of 100",
            )
            m1, m2, m3 = st.columns(3)
            m1.metric("Experience", f"{analysis.estimated_years:.1f} yrs")
            m2.metric("Action verbs", f"{len(analysis.action_verbs_found)}")
            m3.metric("Impact metrics", f"{analysis.quantified_metrics_count}")

        with st.container(border=True):
            st.subheader("Profile & section checklist", icon=":material/fact_check:")
            cl, cr = st.columns(2)
            with cl:
                st.markdown(f":{'green' if analysis.email else 'red'}[**Email:**] {analysis.email or 'Missing'}")
                st.markdown(f":{'green' if analysis.phone else 'red'}[**Phone:**] {analysis.phone or 'Missing'}")
                st.markdown(f":{'green' if analysis.has_linkedin else 'orange'}[**LinkedIn:**] {'Found' if analysis.has_linkedin else 'Missing'}")
                st.markdown(f":{'green' if analysis.has_github else 'orange'}[**GitHub:**] {'Found' if analysis.has_github else 'Missing'}")
            with cr:
                for sec, ok in analysis.sections_found.items():
                    icon_txt = ":material/check_circle:" if ok else ":material/warning:"
                    color_txt = "green" if ok else "orange"
                    st.markdown(f"{icon_txt} :{color_txt}[{sec}]")

    with right:
        with st.container(border=True):
            st.subheader("5-pillar ATS score breakdown", icon=":material/bar_chart:")
            bd_df = pd.DataFrame(
                [{"Pillar": k, "Points": v} for k, v in analysis.score_breakdown.items()]
            ).sort_values("Points", ascending=True)
            fig_bd = px.bar(
                bd_df,
                x="Points",
                y="Pillar",
                orientation="h",
                text=bd_df["Points"].map(lambda v: f"{v:.1f}"),
                color_discrete_sequence=["#047857"],
            )
            fig_bd.update_traces(textposition="outside", cliponaxis=False)
            fig_bd.update_layout(
                height=245,
                margin=dict(l=8, r=28, t=6, b=6),
                xaxis=dict(range=[0, 29], title="Points earned"),
                yaxis_title="",
                plot_bgcolor="#F8FAFC",
                paper_bgcolor="rgba(0,0,0,0)",
            )
            st.plotly_chart(
                fig_bd,
                width="stretch",
                alt="Horizontal bar chart showing points earned across five ATS scoring pillars",
            )

        with st.container(border=True):
            st.subheader("Extracted skills by category", icon=":material/psychology:")
            if not analysis.skills_by_category:
                st.info("No recognized skills found yet. Add a Skills section or build a resume in the Create resume tab.", icon=":material/info:")
            else:
                for cat, sk_list in analysis.skills_by_category.items():
                    st.markdown(f"**{cat}** ({len(sk_list)})")
                    skill_badges(sk_list, color="green")

    st.subheader("Prioritized AI recommendations", icon=":material/lightbulb:")
    for rec in analysis.recommendations:
        lvl = rec["level"]
        if lvl == "high":
            st.error(rec["body"], title=rec["title"], icon=":material/priority_high:")
        elif lvl == "warn":
            st.warning(rec["body"], title=rec["title"], icon=":material/warning:")
        elif lvl == "good":
            st.success(rec["body"], title=rec["title"], icon=":material/verified:")
        else:
            st.info(rec["body"], title=rec["title"], icon=":material/info:")

    if llm_mode != "Local AI rubric (no key)":
        if st.button("Generate deep AI critique & bullet rewrites", icon=":material/auto_awesome:", type="primary"):
            if not api_key:
                st.warning("Paste your Gemini or OpenAI API key in the sidebar first.", title="API key required")
            else:
                with st.spinner("Generating tailored recruiter critique..."):
                    try:
                        critique = generate_llm_critique(analysis, top_jobs, llm_mode, api_key)
                        st.success("Critique generated successfully.", icon=":material/check_circle:")
                        st.markdown(critique)
                    except Exception as exc:
                        st.error(f"API call failed: {exc}", title="LLM request error")

# ====================== TAB 2: CREATE RESUME STUDIO ========================
with tab_create:
    st.subheader("Create an ATS-friendly resume", icon=":material/edit_document:")
    st.caption(
        "Fill out your details, pick a template, preview live on the right, download as PDF / Markdown / TXT, "
        "or send it directly to the ATS Analyzer & Job Matcher."
    )

    b_left, b_right = st.columns([1.18, 1.0], gap="large")
    bd = st.session_state.builder_data

    with b_left:
        with st.container(border=True):
            st.markdown("**1. Design template & header**")
            template_choice = st.segmented_control(
                "PDF resume template",
                options=list(TEMPLATES.keys()),
                default=st.session_state.builder_template,
                key="tmpl_picker",
            )
            if template_choice:
                st.session_state.builder_template = template_choice

            r1, r2 = st.columns(2)
            with r1:
                bd["name"] = st.text_input("Full name", value=bd["name"], key="rb_name")
                bd["email"] = st.text_input("Email address", value=bd["email"], key="rb_email")
                bd["location"] = st.text_input("Location", value=bd["location"], key="rb_loc")
                bd["linkedin"] = st.text_input("LinkedIn URL", value=bd["linkedin"], key="rb_li")
            with r2:
                bd["headline"] = st.text_input("Target role / headline", value=bd["headline"], key="rb_head")
                bd["phone"] = st.text_input("Phone number", value=bd["phone"], key="rb_phone")
                bd["years_exp"] = st.text_input("Years of experience", value=bd["years_exp"], key="rb_yrs")
                bd["github"] = st.text_input("GitHub / portfolio URL", value=bd["github"], key="rb_gh")

        with st.container(border=True):
            sh1, sh2 = st.columns([2.6, 1.4], vertical_alignment="bottom")
            with sh1:
                st.markdown("**2. Summary & skills**")
            with sh2:
                if st.button("Auto-draft summary", icon=":material/auto_awesome:", width="stretch", key="rb_autodraft"):
                    bd["summary"] = auto_draft_summary(bd["headline"], bd["years_exp"], bd["skills"])
                    st.rerun()

            bd["summary"] = st.text_area("Professional summary", value=bd["summary"], height=95, key="rb_summary")
            bd["skills"] = st.text_area(
                "Skills (comma-separated)",
                value=bd["skills"],
                height=72,
                help="Separate skills with commas for optimal ATS parsing.",
                key="rb_skills",
            )

        with st.container(border=True):
            st.markdown("**3. Experience, projects & education**")
            bd["experience"] = st.text_area(
                "Work experience (prefix bullets with '- ')",
                value=bd["experience"],
                height=120,
                key="rb_exp",
            )
            bd["projects"] = st.text_area(
                "Key projects (prefix bullets with '- ')",
                value=bd["projects"],
                height=105,
                key="rb_proj",
            )
            e1, e2 = st.columns(2)
            with e1:
                bd["education"] = st.text_area("Education", value=bd["education"], height=75, key="rb_edu")
            with e2:
                bd["certifications"] = st.text_area("Certifications & awards", value=bd["certifications"], height=75, key="rb_cert")

    # Build live PDF / Markdown / TXT bytes from current form values
    live_template = st.session_state.builder_template
    live_pdf_bytes = build_resume_pdf_bytes(bd, template_name=live_template)
    live_txt = build_resume_plain_text(bd)
    live_md = build_resume_markdown(bd)
    live_analysis = analyze_resume(safe_filename(bd["name"], "pdf"), live_txt)
    live_file_stem = safe_filename(f"{bd['name']}_resume", "pdf")[:-4]

    with b_right:
        with st.container(border=True):
            st.subheader("Live resume actions", icon=":material/rocket_launch:")
            pv1, pv2 = st.columns(2)
            pv1.metric("Live ATS score", f"{live_analysis.ats_score:.1f} / 100", delta=f"Grade {live_analysis.ats_grade}")
            pv2.metric("Detected skills", f"{len(live_analysis.skills)}", delta=f"{live_analysis.quantified_metrics_count} metrics")

            if st.button(
                "Use this resume for analysis & job matching",
                icon=":material/analytics:",
                type="primary",
                width="stretch",
                key="rb_activate",
            ):
                st.session_state.active_created_resume = {
                    "filename": f"{live_file_stem}.pdf",
                    "text": live_txt,
                    "pdf_bytes": live_pdf_bytes,
                }
                st.session_state.input_source = "Created"
                st.success(f"Loaded `{live_file_stem}.pdf` into Analyze & ATS and Job matches!", icon=":material/check_circle:")
                st.rerun()

            dl1, dl2, dl3 = st.columns(3)
            with dl1:
                st.download_button(
                    "PDF",
                    data=live_pdf_bytes,
                    file_name=f"{live_file_stem}.pdf",
                    mime="application/pdf",
                    icon=":material/picture_as_pdf:",
                    width="stretch",
                    key="rb_dl_pdf",
                )
            with dl2:
                st.download_button(
                    "Markdown",
                    data=live_md.encode("utf-8"),
                    file_name=f"{live_file_stem}.md",
                    mime="text/markdown",
                    icon=":material/markdown:",
                    width="stretch",
                    key="rb_dl_md",
                )
            with dl3:
                st.download_button(
                    "TXT",
                    data=live_txt.encode("utf-8"),
                    file_name=f"{live_file_stem}.txt",
                    mime="text/plain",
                    icon=":material/description:",
                    width="stretch",
                    key="rb_dl_txt",
                )

        with st.container(border=True):
            st.caption(f"Live preview — template: **{live_template}**")
            st.markdown(live_md)

# ====================== TAB 3: JOB MATCHES =================================
with tab_jobs:
    st.subheader(f"Top {len(top_jobs)} recommended roles for {analysis.source_name}", icon=":material/work:")
    if not top_jobs:
        st.warning("No jobs match the current sidebar filters. Try selecting more work modes or experience levels.", title="No matches found")
    else:
        chart_df = pd.DataFrame(
            [
                {"Role": f"{j.title} ({j.company})", "Match %": j.match_score, "Domain": j.domain}
                for j in reversed(top_jobs)
            ]
        )
        fig_jobs = px.bar(
            chart_df,
            x="Match %",
            y="Role",
            color="Domain",
            orientation="h",
            text=chart_df["Match %"].map(lambda v: f"{v:.1f}%"),
            title="Hybrid match score (skill overlap + TF-IDF similarity + experience fit)",
            color_discrete_sequence=["#047857", "#0D9488", "#0284C7", "#6D28D9", "#D97706"],
        )
        fig_jobs.update_traces(textposition="outside", cliponaxis=False)
        fig_jobs.update_layout(
            height=max(290, len(top_jobs) * 44),
            xaxis_range=[0, 108],
            yaxis_title="",
            plot_bgcolor="#F8FAFC",
            paper_bgcolor="rgba(0,0,0,0)",
        )
        st.plotly_chart(
            fig_jobs,
            width="stretch",
            alt="Horizontal bar chart ranking recommended jobs by hybrid match percentage",
        )

        for j in top_jobs:
            with st.container(border=True):
                hl, hr = st.columns([4.2, 1.0], vertical_alignment="center")
                with hl:
                    st.markdown(f"#### {j.title} — *{j.company}*")
                    st.markdown(
                        f":blue-badge[{j.domain}] :gray-badge[{j.experience_level}] "
                        f":gray-badge[{j.work_mode} · {j.location}] :green-badge[{j.salary_range}]"
                    )
                with hr:
                    st.metric("Match score", f"{j.match_score:.1f}%")
                st.caption(j.description)
                sc1, sc2 = st.columns(2)
                with sc1:
                    st.markdown(f"**Matched skills ({len(j.matched_skills)})**")
                    skill_badges(j.matched_skills, color="green")
                with sc2:
                    st.markdown(f"**Missing required skills ({len(j.missing_skills)})**")
                    if j.missing_skills:
                        skill_badges(j.missing_skills, color="red")
                    else:
                        st.markdown(":green-badge[All required skills matched!]")

        export_rows = [
            {
                "job_id": j.job_id,
                "title": j.title,
                "company": j.company,
                "domain": j.domain,
                "work_mode": j.work_mode,
                "salary_range": j.salary_range,
                "match_score_pct": j.match_score,
                "matched_skills": ", ".join(j.matched_skills),
                "missing_skills": ", ".join(j.missing_skills),
            }
            for j in top_jobs
        ]
        ex1, ex2 = st.columns(2)
        with ex1:
            st.download_button(
                "Download recommendations (CSV)",
                data=pd.DataFrame(export_rows).to_csv(index=False).encode("utf-8"),
                file_name="recommended_jobs_report.csv",
                mime="text/csv",
                icon=":material/download:",
                width="stretch",
            )
        with ex2:
            st.download_button(
                "Download recommendations (JSON)",
                data=json.dumps(export_rows, indent=2).encode("utf-8"),
                file_name="recommended_jobs_report.json",
                mime="application/json",
                icon=":material/data_object:",
                width="stretch",
            )

# ====================== TAB 4: JD MATCHER & ROADMAP ========================
with tab_jd:
    st.subheader("Custom job description (JD) matcher", icon=":material/compare_arrows:")
    jd_input = st.text_area("Paste any target job description", value=DEFAULT_JD, height=130)
    jd_res = match_custom_jd(analysis, jd_input)

    jl, jr = st.columns([1.0, 1.35], gap="large")
    with jl:
        with st.container(border=True):
            st.plotly_chart(
                make_gauge(jd_res.match_pct, "Resume vs. JD match", "#047857" if jd_res.match_pct >= 70 else "#D97706"),
                width="stretch",
                alt=f"Resume versus job description match gauge showing {jd_res.match_pct:.1f} out of 100",
            )
            jc1, jc2 = st.columns(2)
            jc1.metric("Skill overlap", f"{jd_res.skill_pct:.1f}%")
            jc2.metric("Text similarity", f"{jd_res.tfidf_pct:.1f}%")

    with jr:
        with st.container(border=True):
            st.markdown(f"**Matched JD keywords ({len(jd_res.matched_skills)})**")
            skill_badges(jd_res.matched_skills, color="green")
            st.space("small")
            st.markdown(f"**Missing JD skills ({len(jd_res.missing_skills)})**")
            skill_badges(jd_res.missing_skills, color="red")

        st.subheader("30-day upskilling roadmap", icon=":material/route:")
        if not jd_res.roadmap:
            st.success("Your resume already covers every recognized skill in this job description!", icon=":material/verified:")
        else:
            for sk, tip in jd_res.roadmap:
                st.info(tip, title=sk, icon=":material/school:")

# ====================== TAB 5: DATASET & ARCHITECTURE ======================
with tab_data:
    st.subheader("System architecture diagram", icon=":material/account_tree:")
    arch_p = ASSETS_DIR / "architecture_diagram.png"
    if arch_p.exists():
        st.image(
            str(arch_p),
            width="stretch",
            alt="End-to-end architecture diagram showing resume parsing, ATS scoring, hybrid job matching, and Streamlit UI",
        )

    st.subheader("Recommender benchmark (3 sample resumes)", icon=":material/leaderboard:")
    e1, e2, e3, e4 = st.columns(4)
    e1.metric("Top-1 domain accuracy", f"{eval_sum['top_1_domain_accuracy_pct']:.1f}%", border=True)
    e2.metric("Top-3 precision", f"{eval_sum['top_3_precision_pct']:.1f}%", border=True)
    e3.metric("Avg ATS score", f"{eval_sum['avg_ats_score']:.1f} / 100", border=True)
    e4.metric("Avg latency", f"{eval_sum['avg_latency_ms']:.1f} ms", border=True)

    st.subheader("Jobs dataset explorer (jobs_dataset.csv)", icon=":material/database:")
    sel_dom = st.multiselect(
        "Filter by domain",
        options=sorted(jobs_df["domain"].unique()),
        default=sorted(jobs_df["domain"].unique()),
    )
    fdf = jobs_df[jobs_df["domain"].isin(sel_dom)]
    st.dataframe(
        fdf[["job_id", "title", "company", "domain", "experience_level", "work_mode", "salary_range", "required_skills"]],
        width="stretch",
        hide_index=True,
        height=310,
        alt="Interactive table of job postings from jobs_dataset.csv filtered by domain",
    )

    d1, d2, d3, d4 = st.columns(4)
    with d1:
        st.download_button(
            "Download jobs CSV",
            data=jobs_df.to_csv(index=False).encode("utf-8"),
            file_name="jobs_dataset.csv",
            mime="text/csv",
            icon=":material/download:",
            width="stretch",
        )
    for col, (lbl, sfile) in zip([d2, d3, d4], list(SAMPLE_OPTIONS.items())):
        spath = SAMPLE_DIR / sfile
        if spath.exists():
            with col:
                st.download_button(
                    f"Sample: {lbl.split(' ')[0]}",
                    data=spath.read_bytes(),
                    file_name=sfile,
                    mime="application/pdf",
                    icon=":material/picture_as_pdf:",
                    width="stretch",
                )

st.caption("AI Resume Studio · Built with Python, pypdf, Scikit-learn, Plotly, ReportLab & Streamlit · Developed with Google Antigravity")
