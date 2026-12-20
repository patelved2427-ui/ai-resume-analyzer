"""
Automated Evaluation & Visualization Pipeline for the
AI Resume Analyzer and Job Recommendation System.

Evaluates the analyzer and hybrid recommender across all 3 sample resumes
against the 35-job catalog (`jobs_dataset.csv`), checks Top-1 / Top-3
domain accuracy, ATS scores, and latency, and renders high-res charts
under `assets/` for the Project Report PDF and README.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from analyzer_engine import analyze_resume, extract_text_from_pdf_path, recommend_jobs
from generate_dataset import JOBS_CSV, SAMPLE_DIR, generate_all

BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "model"
ASSETS_DIR = BASE_DIR / "assets"

EXPECTED_DOMAINS = {
    "data_ml_resume.pdf": {"AI / ML", "Data Science", "Data Analytics"},
    "fullstack_resume.pdf": {"Software Eng"},
    "cloud_devops_resume.pdf": {"Cloud / DevOps", "Cybersecurity"},
}


def set_style() -> None:
    sns.set_theme(style="whitegrid", context="notebook")
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "axes.titlesize": 12.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 10,
            "axes.edgecolor": "#CBD5E1",
            "grid.color": "#E2E8F0",
            "figure.facecolor": "white",
            "axes.facecolor": "#F8FAFC",
        }
    )


def save_architecture_diagram(output_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(11, 3.65), dpi=180)
    ax.set_xlim(0, 11)
    ax.set_ylim(0, 3.65)
    ax.axis("off")
    fig.patch.set_facecolor("white")

    ax.text(
        5.5,
        3.22,
        "AI Resume Analyzer & Job Recommendation System — Architecture",
        ha="center",
        va="center",
        fontsize=13,
        fontweight="bold",
        color="#0F172A",
    )

    steps = [
        ("1. Resume Input", "PDF / TXT / Paste\nvia pypdf extractor\n(3 demo resumes)", "#064E3B", "#D1FAE5"),
        ("2. NLP Parsing", "80+ skills taxonomy,\nsections, verbs,\nmetrics & contact", "#0F766E", "#CCFBF1"),
        ("3. ATS Scoring", "5-Pillar transparent\n0–100 score rubric\n& AI critique", "#1D4ED8", "#DBEAFE"),
        ("4. Hybrid Match", "TF-IDF cosine +\nSkill overlap + Exp\nvs. 35 job postings", "#7C3AED", "#EDE9FE"),
        ("5. Dashboard", "Top-K Roles, JD Gap,\n30-Day Roadmap &\nOptional LLM", "#BE123C", "#FFE4E6"),
    ]

    box_w, box_h = 1.85, 1.86
    start_x, y0, gap = 0.35, 0.78, 0.28
    for idx, (title, body, edge, fill) in enumerate(steps):
        x = start_x + idx * (box_w + gap)
        rect = mpatches.FancyBboxPatch(
            (x, y0),
            box_w,
            box_h,
            boxstyle="round,pad=0.06,rounding_size=0.14",
            linewidth=2.0,
            edgecolor=edge,
            facecolor=fill,
        )
        ax.add_patch(rect)
        ax.text(x + box_w / 2, y0 + box_h - 0.38, title, ha="center", va="center", fontsize=9.4, fontweight="bold", color=edge)
        ax.text(x + box_w / 2, y0 + 0.74, body, ha="center", va="center", fontsize=8.2, color="#1E293B", linespacing=1.45)
        if idx < len(steps) - 1:
            ax.annotate(
                "",
                xy=(x + box_w + gap - 0.04, y0 + box_h / 2),
                xytext=(x + box_w + 0.04, y0 + box_h / 2),
                arrowprops=dict(arrowstyle="-|>", color="#475569", lw=2.0, mutation_scale=16),
            )

    ax.text(
        5.5,
        0.30,
        "Tech Stack: Python • pypdf • Scikit-learn (TF-IDF) • Pandas • NumPy • Plotly • Streamlit • Gemini / OpenAI (Optional)",
        ha="center",
        va="center",
        fontsize=8.6,
        color="#475569",
    )
    plt.tight_layout(pad=0.4)
    fig.savefig(output_path, bbox_inches="tight", dpi=180)
    plt.close(fig)


def generate_charts(jobs_df: pd.DataFrame, profile_results: List[Dict]) -> None:
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    set_style()

    # 1. Architecture Diagram
    save_architecture_diagram(ASSETS_DIR / "architecture_diagram.png")

    # 2. Jobs Dataset Overview (Domain Counts + Work Mode Split)
    fig, axes = plt.subplots(1, 2, figsize=(11.4, 4.2), dpi=170)
    dom_counts = jobs_df["domain"].value_counts().sort_values(ascending=True)
    bars = axes[0].barh(dom_counts.index, dom_counts.values, color="#047857", edgecolor="white")
    for bar in bars:
        w = bar.get_width()
        axes[0].text(w + 0.15, bar.get_y() + bar.get_height() / 2, f"{int(w)}", va="center", fontsize=9, fontweight="bold", color="#0F172A")
    axes[0].set_title("Job Roles by Domain (jobs_dataset.csv)")
    axes[0].set_xlabel("Number of Job Postings")
    axes[0].set_xlim(0, dom_counts.max() * 1.2)

    wm_counts = jobs_df["work_mode"].value_counts()
    exp_counts = jobs_df["experience_level"].value_counts()
    x = np.arange(len(exp_counts))
    axes[1].bar(exp_counts.index, exp_counts.values, color=["#047857", "#0D9488", "#1D4ED8"], edgecolor="white", width=0.55)
    for idx, val in enumerate(exp_counts.values):
        axes[1].text(idx, val + 0.4, f"{int(val)}", ha="center", fontsize=9.5, fontweight="bold", color="#0F172A")
    axes[1].set_title(f"Roles by Experience Level (n={len(jobs_df)})")
    axes[1].set_ylabel("Number of Job Postings")
    axes[1].set_ylim(0, exp_counts.max() * 1.22)
    plt.tight_layout(pad=1.6)
    fig.savefig(ASSETS_DIR / "jobs_overview.png", bbox_inches="tight", dpi=170)
    plt.close(fig)

    # 3. Sample Resumes ATS Score & Skills Count Comparison
    names = [r["label"] for r in profile_results]
    ats_scores = [r["ats_score"] for r in profile_results]
    top_match = [r["top_1_score"] for r in profile_results]
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.0), dpi=170)
    x = np.arange(len(names))
    w = 0.34
    b1 = axes[0].bar(x - w / 2, ats_scores, w, label="ATS Score (/100)", color="#047857")
    b2 = axes[0].bar(x + w / 2, top_match, w, label="Top-1 Job Match %", color="#0284C7")
    for b in list(b1) + list(b2):
        h = b.get_height()
        axes[0].text(b.get_x() + b.get_width() / 2, h + 1.5, f"{h:.1f}", ha="center", fontsize=8.8, fontweight="bold", color="#0F172A")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(names, fontsize=9)
    axes[0].set_ylim(0, 114)
    axes[0].set_ylabel("Score")
    axes[0].set_title("ATS Score & Top-1 Match by Sample Resume")
    axes[0].legend(frameon=True, fontsize=8.2)

    skill_counts = [r["skills_count"] for r in profile_results]
    bars_s = axes[1].bar(names, skill_counts, color=["#064E3B", "#0F766E", "#0D9488"], width=0.52)
    for b in bars_s:
        h = b.get_height()
        axes[1].text(b.get_x() + b.get_width() / 2, h + 0.5, f"{int(h)} skills", ha="center", fontsize=9, fontweight="bold", color="#0F172A")
    axes[1].set_ylim(0, max(skill_counts) * 1.24)
    axes[1].set_ylabel("Recognized Skills")
    axes[1].set_title("Extracted Skills per Sample Resume")
    plt.tight_layout(pad=1.6)
    fig.savefig(ASSETS_DIR / "sample_resume_benchmark.png", bbox_inches="tight", dpi=170)
    plt.close(fig)

    # 4. Top-5 Matches for Primary Sample Resume (AI/ML)
    ml_matches = profile_results[0]["top_matches"][:5]
    titles = [m["title"] for m in reversed(ml_matches)]
    scores = [m["match_score"] for m in reversed(ml_matches)]
    fig, ax = plt.subplots(figsize=(9.2, 3.85), dpi=170)
    bars_m = ax.barh(titles, scores, color=["#34D399"] * 4 + ["#047857"], edgecolor="white")
    for b in bars_m:
        w_val = b.get_width()
        ax.text(w_val + 1.1, b.get_y() + b.get_height() / 2, f"{w_val:.1f}%", va="center", fontsize=9, fontweight="bold", color="#0F172A")
    ax.set_xlim(0, 108)
    ax.set_xlabel("Hybrid Match Score (%)")
    ax.set_title("Top-5 Recommended Jobs for AI / ML Sample Resume")
    plt.tight_layout()
    fig.savefig(ASSETS_DIR / "top_matches_ml.png", bbox_inches="tight", dpi=170)
    plt.close(fig)


def run_evaluation() -> Dict:
    if not JOBS_CSV.exists() or not (SAMPLE_DIR / "data_ml_resume.pdf").exists():
        generate_all()

    jobs_df = pd.read_csv(JOBS_CSV)
    label_map = {
        "data_ml_resume.pdf": "AI / ML Resume",
        "fullstack_resume.pdf": "Full-Stack Resume",
        "cloud_devops_resume.pdf": "Cloud / DevOps",
    }

    profile_results: List[Dict] = []
    top1_hits, top3_hits, latencies = [], [], []

    for fname, valid_domains in EXPECTED_DOMAINS.items():
        text = extract_text_from_pdf_path(SAMPLE_DIR / fname)
        analysis = analyze_resume(fname, text)
        matches, lat_ms = recommend_jobs(analysis, jobs_df, top_k=5)

        t1_ok = 1 if (matches and matches[0].domain in valid_domains) else 0
        t3_ok = 1 if all(m.domain in valid_domains for m in matches[:3]) else 0
        top1_hits.append(t1_ok)
        top3_hits.append(t3_ok)
        latencies.append(lat_ms)

        profile_results.append(
            {
                "file": fname,
                "label": label_map[fname],
                "ats_score": analysis.ats_score,
                "ats_grade": analysis.ats_grade,
                "skills_count": len(analysis.skills),
                "quant_metrics": analysis.quantified_metrics_count,
                "top_1_title": matches[0].title if matches else "N/A",
                "top_1_domain": matches[0].domain if matches else "N/A",
                "top_1_score": matches[0].match_score if matches else 0.0,
                "top_1_hit": bool(t1_ok),
                "top_3_all_in_domain": bool(t3_ok),
                "latency_ms": lat_ms,
                "top_matches": [
                    {
                        "title": m.title,
                        "company": m.company,
                        "domain": m.domain,
                        "match_score": m.match_score,
                    }
                    for m in matches
                ],
            }
        )

    summary = {
        "total_jobs": int(len(jobs_df)),
        "total_domains": int(jobs_df["domain"].nunique()),
        "resumes_tested": len(profile_results),
        "top_1_domain_accuracy_pct": round(float(np.mean(top1_hits) * 100.0), 1),
        "top_3_precision_pct": round(float(np.mean(top3_hits) * 100.0), 1),
        "avg_ats_score": round(float(np.mean([r["ats_score"] for r in profile_results])), 1),
        "avg_latency_ms": round(float(np.mean(latencies)), 2),
    }

    payload = {"summary": summary, "profiles": profile_results}
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    with open(MODEL_DIR / "evaluation_metrics.json", "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    generate_charts(jobs_df, profile_results)
    return payload


if __name__ == "__main__":
    out = run_evaluation()
    s = out["summary"]
    print("=== AI Resume Analyzer & Recommender Benchmark ===")
    print(f"Jobs Catalog: {s['total_jobs']} roles across {s['total_domains']} domains")
    print(f"Top-1 Domain Accuracy: {s['top_1_domain_accuracy_pct']:.1f}%")
    print(f"Top-3 Precision:       {s['top_3_precision_pct']:.1f}%")
    print(f"Avg ATS Score:         {s['avg_ats_score']:.1f} / 100")
    print(f"Avg Match Latency:     {s['avg_latency_ms']:.2f} ms\n")
    for p in out["profiles"]:
        print(
            f"{p['label']:<18} | ATS: {p['ats_score']:>5.1f} ({p['ats_grade']}) | Skills: {p['skills_count']:>2} "
            f"| Top-1: {p['top_1_title']} ({p['top_1_score']:.1f}%)"
        )
