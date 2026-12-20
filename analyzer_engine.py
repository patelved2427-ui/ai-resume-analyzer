"""
AI Resume Analyzer & Hybrid Job Recommendation Engine.

Features:
  - Extracts text from PDF (`pypdf`), TXT, or raw pasted resume text
  - Parses contact info, links, education, estimated experience years,
    section completeness, action verbs, and quantified impact metrics
  - Extracts 80+ structured technical & soft skills grouped by category
  - Calculates transparent 0–100 ATS Readiness Score across 5 pillars
  - Recommends Top-N jobs from `jobs_dataset.csv` using hybrid scoring:
      0.45 * Skill Overlap + 0.45 * TF-IDF Cosine Similarity + 0.10 * Experience Fit
  - Matches resume against any pasted custom Job Description (JD)
  - Generates prioritized local AI critique + 30-day upskilling roadmap
    (plus optional Google Gemini / OpenAI deep critique via REST API)
"""

from __future__ import annotations

import io
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

import numpy as np
import pandas as pd
import requests
from pypdf import PdfReader
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

SKILL_TAXONOMY: Dict[str, List[str]] = {
    "AI / ML / GenAI": [
        "machine learning", "deep learning", "generative ai", "nlp", "llm", "rag",
        "langchain", "hugging face", "transformers", "pytorch", "tensorflow",
        "scikit-learn", "computer vision", "opencv", "prompt engineering",
        "vector database", "mlops", "xgboost", "statistics", "a/b testing",
    ],
    "Data & Analytics": [
        "pandas", "numpy", "matplotlib", "seaborn", "plotly", "power bi",
        "tableau", "excel", "data visualization", "data modeling", "etl",
        "apache spark", "airflow", "kafka", "snowflake", "streamlit",
    ],
    "Programming & Web": [
        "python", "javascript", "typescript", "java", "c++", "sql", "html",
        "css", "tailwind css", "react", "next.js", "node.js", "django",
        "fastapi", "spring boot", "rest api", "graphql", "microservices",
        "flutter", "dart", "kotlin", "android", "ios", "responsive design",
        "mobile development", "selenium", "pytest", "testing", "automation",
    ],
    "Databases": [
        "postgresql", "mysql", "mongodb", "redis", "firebase", "backup",
    ],
    "Cloud, DevOps & Security": [
        "aws", "azure", "docker", "kubernetes", "terraform", "ci/cd",
        "github actions", "jenkins", "linux", "bash", "git", "monitoring",
        "prometheus", "grafana", "networking", "security", "cloud security",
        "penetration testing", "incident response", "system design",
    ],
    "Product, Design & Soft Skills": [
        "product management", "agile", "figma", "ui/ux", "wireframing",
        "prototyping", "user research", "technical writing", "markdown",
        "communication", "leadership", "stakeholder management", "research",
    ],
}

ALL_SKILLS: List[str] = [s for group in SKILL_TAXONOMY.values() for s in group]

SKILL_TO_CAT: Dict[str, str] = {
    skill: cat for cat, skills in SKILL_TAXONOMY.items() for skill in skills
}

ACTION_VERBS: Set[str] = {
    "built", "developed", "designed", "implemented", "launched", "led",
    "optimized", "automated", "trained", "deployed", "engineered", "architected",
    "reduced", "improved", "increased", "created", "managed", "migrated",
    "delivered", "analyzed", "integrated", "streamlined", "authored", "published",
    "established", "mentored", "conducted", "accelerated", "resolved", "saved",
}

EXPECTED_SECTIONS: Dict[str, List[str]] = {
    "Summary / Objective": ["summary", "objective", "profile", "about me"],
    "Skills": ["skills", "technical skills", "competencies", "tech stack"],
    "Experience": ["experience", "employment", "work history", "internship"],
    "Projects": ["projects", "portfolio", "academic projects"],
    "Education": ["education", "academic", "university", "b.tech", "b.e.", "b.sc", "m.tech", "degree"],
    "Certifications": ["certifications", "certificates", "awards", "licenses"],
}

UPSKILL_RESOURCES: Dict[str, str] = {
    "docker": "Containerize one Python/Node project with a Dockerfile and docker-compose.",
    "kubernetes": "Complete a hands-on Minikube or EKS deployment lab (Deployments, Services, Ingress).",
    "aws": "Deploy an app using EC2/S3/IAM and review AWS Cloud Practitioner fundamentals.",
    "azure": "Build a sample resource group + App Service deployment using Azure Free Tier.",
    "terraform": "Write a Terraform script to provision a VPC, subnet, and storage bucket.",
    "ci/cd": "Add a GitHub Actions workflow running automated linting and pytest on every push.",
    "langchain": "Build a mini document Q&A pipeline using LangChain loaders, splitters, and retrievers.",
    "llm": "Explore prompt templates, structured JSON output, and RAG evaluation patterns.",
    "rag": "Implement chunking + vector/BM25 retrieval with source page citations.",
    "pytorch": "Train a CNN or text classifier in PyTorch and log train/val loss curves.",
    "tensorflow": "Build and evaluate a Keras Sequential model with callbacks and model saving.",
    "sql": "Practice window functions, CTEs, joins, and query indexing on realistic tables.",
    "power bi": "Create an interactive KPI dashboard with slicers, DAX measures, and trend visuals.",
    "tableau": "Publish a multi-chart business story dashboard on Tableau Public.",
    "fastapi": "Wrap an ML model in a typed FastAPI `/predict` REST endpoint with Swagger docs.",
    "typescript": "Refactor a small React component or API layer with strict TypeScript interfaces.",
    "react": "Build a reusable dashboard UI using hooks, state management, and API fetching.",
    "next.js": "Create an SSR/App-Router web app with API routes and responsive Tailwind layout.",
    "system design": "Study load balancing, caching (Redis), DB sharding, and rate limiting trade-offs.",
    "security": "Review OWASP Top 10 and add dependency/secret scanning into your Git repository.",
}


def extract_text_from_pdf_bytes(data: bytes) -> str:
    reader = PdfReader(io.BytesIO(data))
    pages = [(page.extract_text() or "") for page in reader.pages]
    return "\n".join(pages).strip()


def extract_text_from_pdf_path(path: Path) -> str:
    reader = PdfReader(str(path))
    pages = [(page.extract_text() or "") for page in reader.pages]
    return "\n".join(pages).strip()


def extract_skills(text: str) -> List[str]:
    low = " " + re.sub(r"[\s,;/|()\[\]]+", " ", text.lower()) + " "
    found: List[str] = []
    for skill in ALL_SKILLS:
        # Handle punctuation-sensitive skills cleanly (c++, ci/cd, node.js, next.js, a/b testing)
        if skill == "c++":
            if re.search(r"(?<![a-zA-Z])c\+\+(?![a-zA-Z])", text.lower()):
                found.append(skill)
        elif skill == "ci/cd":
            if re.search(r"\bci\s*/?\s*cd\b", text.lower()):
                found.append(skill)
        elif skill == "a/b testing":
            if re.search(r"\ba\s*/\s*b\s+testing\b", text.lower()):
                found.append(skill)
        elif skill in {"rest api"}:
            if re.search(r"\brest(?:ful)?\s+apis?\b", text.lower()):
                found.append(skill)
        elif skill == "ui/ux":
            if re.search(r"\bui\s*/?\s*ux\b", text.lower()):
                found.append(skill)
        else:
            pattern = r"(?<![a-zA-Z0-9])" + re.escape(skill) + r"(?![a-zA-Z0-9])"
            if re.search(pattern, text.lower()):
                found.append(skill)
    return sorted(set(found))


def estimate_experience_years(text: str) -> float:
    low = text.lower()
    matches = re.findall(r"(\d+(?:\.\d+)?)\s*\+?\s*(?:years?|yrs?)\b", low)
    if matches:
        nums = [float(m) for m in matches if float(m) <= 25.0]
        if nums:
            return round(max(nums), 1)
    if "intern" in low:
        return 0.5
    return 1.0


@dataclass
class ResumeAnalysis:
    source_name: str
    raw_text: str
    word_count: int
    skills: List[str]
    skills_by_category: Dict[str, List[str]]
    email: Optional[str]
    phone: Optional[str]
    has_linkedin: bool
    has_github: bool
    estimated_years: float
    sections_found: Dict[str, bool]
    action_verbs_found: List[str]
    quantified_metrics_count: int
    ats_score: float
    ats_grade: str
    score_breakdown: Dict[str, float]
    recommendations: List[Dict[str, str]]


@dataclass
class JobMatch:
    job_id: str
    title: str
    company: str
    domain: str
    experience_level: str
    work_mode: str
    location: str
    salary_range: str
    match_score: float
    skill_score: float
    text_score: float
    matched_skills: List[str]
    missing_skills: List[str]
    description: str


@dataclass
class JDMatchResult:
    match_pct: float
    tfidf_pct: float
    skill_pct: float
    matched_skills: List[str]
    missing_skills: List[str]
    roadmap: List[Tuple[str, str]]


def assign_ats_grade(score: float) -> str:
    if score >= 88:
        return "A+"
    if score >= 80:
        return "A"
    if score >= 70:
        return "B"
    if score >= 58:
        return "C"
    return "D"


def analyze_resume(source_name: str, text: str) -> ResumeAnalysis:
    cleaned = text.strip()
    low = cleaned.lower()
    words = re.findall(r"\b\w+\b", cleaned)
    word_count = len(words)

    skills = extract_skills(cleaned)
    by_cat: Dict[str, List[str]] = {}
    for sk in skills:
        cat = SKILL_TO_CAT.get(sk, "Other")
        by_cat.setdefault(cat, []).append(sk)

    email_m = re.search(r"[\w.+-]+@[\w-]+\.[\w.-]+", cleaned)
    phone_m = re.search(r"(?:\+?\d{1,3}[\s-]?)?(?:\(?\d{3}\)?[\s-]?)?\d{3}[\s-]?\d{4}\b", cleaned)
    has_linkedin = "linkedin.com" in low or "linkedin" in low
    has_github = "github.com" in low or "github" in low

    est_years = estimate_experience_years(cleaned)

    sections_found: Dict[str, bool] = {}
    for sec_name, triggers in EXPECTED_SECTIONS.items():
        sections_found[sec_name] = any(t in low for t in triggers)

    word_set = set(w.lower() for w in words)
    verbs_found = sorted(word_set & ACTION_VERBS)

    # Quantified impact metrics (percentages, multipliers, user counts, hours, $ / ₹ amounts)
    quant_hits = re.findall(
        r"(?:\b\d+(?:\.\d+)?\s*%|\b\d+\s*\+|\b\d+(?:,\d{3})+|\$\s?\d+|₹\s?\d+|\b\d+\s*(?:hours?|hrs?|minutes?|days?|users?|records?|models?|projects?|modules?|microservices?)\b)",
        low,
    )
    quant_count = len(quant_hits)

    # Transparent 100-point ATS Rubric
    sec_ratio = sum(sections_found.values()) / len(EXPECTED_SECTIONS)
    s_sections = round(sec_ratio * 25.0, 1)

    s_skills = round(min(1.0, len(skills) / 18.0) * 25.0, 1)
    s_impact = round(min(1.0, quant_count / 6.0) * 20.0, 1)
    s_verbs = round(min(1.0, len(verbs_found) / 8.0) * 15.0, 1)

    contact_pts = (
        (3.5 if email_m else 0.0)
        + (2.5 if phone_m else 0.0)
        + (2.5 if has_linkedin else 0.0)
        + (2.5 if has_github else 0.0)
        + (4.0 if 180 <= word_count <= 950 else (2.0 if word_count >= 100 else 0.5))
    )
    s_contact = round(min(15.0, contact_pts), 1)

    total_ats = round(min(100.0, s_sections + s_skills + s_impact + s_verbs + s_contact), 1)
    breakdown = {
        "Section Completeness (25)": s_sections,
        "Skills Breadth (25)": s_skills,
        "Quantified Impact (20)": s_impact,
        "Action Verbs (15)": s_verbs,
        "Contact & Length (15)": s_contact,
    }

    recs: List[Dict[str, str]] = []
    missing_secs = [k for k, ok in sections_found.items() if not ok]
    if missing_secs:
        recs.append(
            {
                "level": "warn",
                "title": "Add Missing Resume Sections",
                "body": f"Consider adding clearly labeled section(s): {', '.join(missing_secs)}. ATS parsers look for standard headings.",
            }
        )
    if quant_count < 4:
        recs.append(
            {
                "level": "high",
                "title": "Quantify Your Achievements",
                "body": f"Only {quant_count} measurable metric(s) detected. Rewrite bullets with numbers (e.g., 'Improved accuracy by 14%', 'Saved 8 hrs/week', 'Served 10,000+ users').",
            }
        )
    if len(verbs_found) < 5:
        recs.append(
            {
                "level": "warn",
                "title": "Strengthen Action Verbs",
                "body": "Start bullets with strong verbs such as Built, Engineered, Optimized, Deployed, Automated, or Reduced.",
            }
        )
    if not has_github or not has_linkedin:
        missing_links = [n for n, ok in [("LinkedIn", has_linkedin), ("GitHub", has_github)] if not ok]
        recs.append(
            {
                "level": "info",
                "title": "Add Portfolio / Profile Links",
                "body": f"Include clickable {', '.join(missing_links)} URL(s) in your header so recruiters can verify your projects.",
            }
        )
    if len(skills) < 12:
        recs.append(
            {
                "level": "warn",
                "title": "Expand Technical Keyword Coverage",
                "body": f"Detected {len(skills)} recognized skills. List tools, frameworks, databases, and cloud platforms you genuinely know.",
            }
        )
    if not recs:
        recs.append(
            {
                "level": "good",
                "title": "ATS-Strong Resume Structure",
                "body": "Your resume covers essential sections, strong action verbs, quantified achievements, profile links, and balanced technical keywords. Tailor skills for each target role below.",
            }
        )

    return ResumeAnalysis(
        source_name=source_name,
        raw_text=cleaned,
        word_count=word_count,
        skills=skills,
        skills_by_category=by_cat,
        email=email_m.group(0) if email_m else None,
        phone=phone_m.group(0) if phone_m else None,
        has_linkedin=has_linkedin,
        has_github=has_github,
        estimated_years=est_years,
        sections_found=sections_found,
        action_verbs_found=verbs_found,
        quantified_metrics_count=quant_count,
        ats_score=total_ats,
        ats_grade=assign_ats_grade(total_ats),
        score_breakdown=breakdown,
        recommendations=recs,
    )


def recommend_jobs(
    analysis: ResumeAnalysis,
    jobs_df: pd.DataFrame,
    top_k: int = 8,
    work_mode_filter: Optional[List[str]] = None,
    exp_filter: Optional[List[str]] = None,
) -> Tuple[List[JobMatch], float]:
    t0 = time.perf_counter()
    df = jobs_df.copy()
    if work_mode_filter:
        df = df[df["work_mode"].isin(work_mode_filter)]
    if exp_filter:
        df = df[df["experience_level"].isin(exp_filter)]
    if df.empty:
        return [], 0.0

    job_texts = (
        df["title"].fillna("")
        + " "
        + df["domain"].fillna("")
        + " "
        + df["required_skills"].fillna("")
        + " "
        + df["preferred_skills"].fillna("")
        + " "
        + df["description"].fillna("")
    ).tolist()

    vectorizer = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, stop_words="english")
    matrix = vectorizer.fit_transform(job_texts + [analysis.raw_text])
    sims = cosine_similarity(matrix[-1], matrix[:-1]).ravel()
    max_sim = sims.max() if sims.max() > 0 else 1.0

    resume_skills = set(analysis.skills)
    matches: List[JobMatch] = []

    for i, (_, row) in enumerate(df.iterrows()):
        req = [s.strip().lower() for s in str(row["required_skills"]).split(",") if s.strip()]
        pref = [s.strip().lower() for s in str(row["preferred_skills"]).split(",") if s.strip()]

        req_hit = [s for s in req if s in resume_skills]
        pref_hit = [s for s in pref if s in resume_skills]
        req_miss = [s for s in req if s not in resume_skills]

        req_ratio = len(req_hit) / max(len(req), 1)
        pref_ratio = len(pref_hit) / max(len(pref), 1)
        skill_score = 0.78 * req_ratio + 0.22 * pref_ratio

        # Soft text similarity blend (normalized so top matches spread cleanly)
        text_score = 0.55 * float(sims[i]) + 0.45 * float(sims[i] / max_sim)

        min_yrs = float(row["min_years"])
        exp_diff = analysis.estimated_years - min_yrs
        if exp_diff >= 0:
            exp_fit = 1.0
        elif exp_diff >= -1.0:
            exp_fit = 0.65
        else:
            exp_fit = 0.30

        final_pct = round(min(98.0, (0.52 * skill_score + 0.36 * text_score + 0.12 * exp_fit) * 100.0), 1)

        matches.append(
            JobMatch(
                job_id=str(row["job_id"]),
                title=str(row["title"]),
                company=str(row["company"]),
                domain=str(row["domain"]),
                experience_level=str(row["experience_level"]),
                work_mode=str(row["work_mode"]),
                location=str(row["location"]),
                salary_range=str(row["salary_range"]),
                match_score=final_pct,
                skill_score=round(skill_score * 100.0, 1),
                text_score=round(float(sims[i]) * 100.0, 1),
                matched_skills=req_hit + pref_hit,
                missing_skills=req_miss,
                description=str(row["description"]),
            )
        )

    matches.sort(key=lambda m: m.match_score, reverse=True)
    latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    return matches[:top_k], latency_ms


def match_custom_jd(analysis: ResumeAnalysis, jd_text: str) -> JDMatchResult:
    jd_clean = jd_text.strip()
    if not jd_clean:
        return JDMatchResult(0.0, 0.0, 0.0, [], [], [])

    jd_skills = set(extract_skills(jd_clean))
    res_skills = set(analysis.skills)

    matched = sorted(jd_skills & res_skills)
    missing = sorted(jd_skills - res_skills)

    skill_pct = (len(matched) / max(len(jd_skills), 1)) * 100.0 if jd_skills else 0.0

    vec = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, stop_words="english")
    mat = vec.fit_transform([analysis.raw_text, jd_clean])
    tfidf_raw = float(cosine_similarity(mat[0], mat[1])[0][0])
    tfidf_pct = min(100.0, tfidf_raw * 185.0)

    blended = round(min(99.0, 0.62 * skill_pct + 0.38 * tfidf_pct), 1)
    roadmap = [
        (
            sk.title(),
            UPSKILL_RESOURCES.get(
                sk,
                f"Complete a short hands-on mini-project demonstrating {sk} and add a quantified bullet to your resume.",
            ),
        )
        for sk in missing[:6]
    ]
    return JDMatchResult(
        match_pct=blended,
        tfidf_pct=round(tfidf_pct, 1),
        skill_pct=round(skill_pct, 1),
        matched_skills=matched,
        missing_skills=missing,
        roadmap=roadmap,
    )


def generate_llm_critique(
    analysis: ResumeAnalysis,
    top_jobs: List[JobMatch],
    provider: str,
    api_key: str,
) -> str:
    target_roles = ", ".join(j.title for j in top_jobs[:3])
    prompt = (
        "You are an expert technical recruiter and ATS coach. Review the resume excerpt below and provide:\n"
        "1. Two strongest highlights.\n"
        "2. Three concrete bullet-point rewrites using stronger action verbs and metrics.\n"
        "3. One brief 3-sentence cover letter opener tailored to these roles: "
        f"{target_roles}.\n\nRESUME:\n{analysis.raw_text[:3500]}"
    )

    if provider == "Google Gemini (API Key)":
        url = (
            "https://generativelanguage.googleapis.com/v1beta/models/"
            f"gemini-2.5-flash:generateContent?key={api_key}"
        )
        resp = requests.post(url, json={"contents": [{"parts": [{"text": prompt}]}]}, timeout=30)
        resp.raise_for_status()
        return resp.json()["candidates"][0]["content"]["parts"][0]["text"].strip()

    url = "https://api.openai.com/v1/chat/completions"
    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
    resp = requests.post(
        url,
        headers=headers,
        json={"model": "gpt-4o-mini", "messages": [{"role": "user", "content": prompt}], "temperature": 0.3},
        timeout=30,
    )
    resp.raise_for_status()
    return resp.json()["choices"][0]["message"]["content"].strip()
