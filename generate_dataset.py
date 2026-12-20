"""
Generates the mandatory job dataset (`jobs_dataset.csv`, 35 realistic roles)
and 3 sample resume PDFs under `sample_resumes/` for instant one-click testing.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List

import pandas as pd
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import inch
from reportlab.platypus import HRFlowable, Paragraph, SimpleDocTemplate, Spacer

BASE_DIR = Path(__file__).resolve().parent
JOBS_CSV = BASE_DIR / "jobs_dataset.csv"
SAMPLE_DIR = BASE_DIR / "sample_resumes"

JOBS_DATA: List[Dict] = [
    # --- AI / ML / GenAI ---
    {"job_id": "JOB001", "title": "Junior Machine Learning Engineer", "company": "Nexora AI", "domain": "AI / ML", "experience_level": "Entry (0-2 yrs)", "min_years": 0, "work_mode": "Hybrid", "location": "Bengaluru, India", "salary_range": "₹8L – ₹14L", "required_skills": "python, machine learning, scikit-learn, pandas, numpy, sql", "preferred_skills": "deep learning, docker, git, fastapi", "description": "Build, evaluate, and deploy supervised machine learning models for customer analytics and forecasting pipelines using Python, Scikit-learn, SQL, and Docker."},
    {"job_id": "JOB002", "title": "Generative AI Engineer", "company": "PromptCraft Labs", "domain": "AI / ML", "experience_level": "Mid (2-4 yrs)", "min_years": 2, "work_mode": "Remote", "location": "Remote (Global)", "salary_range": "₹16L – ₹28L", "required_skills": "python, generative ai, llm, rag, langchain, nlp, prompt engineering", "preferred_skills": "fastapi, docker, vector database, aws, pytorch", "description": "Design and scale production RAG pipelines, LLM evaluation harnesses, and agentic workflows with LangChain, FastAPI, vector databases, and prompt engineering."},
    {"job_id": "JOB003", "title": "NLP Engineer", "company": "LexiSense Technologies", "domain": "AI / ML", "experience_level": "Mid (2-4 yrs)", "min_years": 2, "work_mode": "Hybrid", "location": "Hyderabad, India", "salary_range": "₹14L – ₹24L", "required_skills": "python, nlp, transformers, pytorch, machine learning, hugging face", "preferred_skills": "llm, docker, sql, mlops, aws", "description": "Develop text classification, named entity recognition, summarization, and semantic search systems powered by transformer models and PyTorch."},
    {"job_id": "JOB004", "title": "Computer Vision Engineer", "company": "OptiSight Robotics", "domain": "AI / ML", "experience_level": "Mid (2-4 yrs)", "min_years": 2, "work_mode": "Onsite", "location": "Pune, India", "salary_range": "₹15L – ₹25L", "required_skills": "python, deep learning, computer vision, opencv, pytorch, tensorflow", "preferred_skills": "docker, c++, aws, git, mlops", "description": "Train and optimize object detection, image segmentation, and visual inspection neural networks for edge and cloud deployment."},
    {"job_id": "JOB005", "title": "AI Engineer — RAG & Assistants", "company": "CortexDesk", "domain": "AI / ML", "experience_level": "Entry (0-2 yrs)", "min_years": 0, "work_mode": "Hybrid", "location": "Bengaluru, India", "salary_range": "₹10L – ₹16L", "required_skills": "python, generative ai, rag, nlp, streamlit, scikit-learn", "preferred_skills": "llm, langchain, rest api, git, prompt engineering", "description": "Build document Q&A chatbots, semantic search indexes, and Streamlit prototypes using Python, Scikit-learn, RAG, and LLM APIs."},
    {"job_id": "JOB006", "title": "MLOps Engineer", "company": "ScaleML Cloud", "domain": "AI / ML", "experience_level": "Senior (4+ yrs)", "min_years": 4, "work_mode": "Remote", "location": "Remote (India)", "salary_range": "₹24L – ₹38L", "required_skills": "python, mlops, docker, kubernetes, aws, ci/cd, machine learning", "preferred_skills": "terraform, linux, git, monitoring, pytorch", "description": "Automate ML model training, versioning, monitoring, and low-latency Kubernetes serving pipelines across multi-cloud environments."},
    {"job_id": "JOB007", "title": "Deep Learning Research Associate", "company": "DeepNova Research", "domain": "AI / ML", "experience_level": "Entry (0-2 yrs)", "min_years": 0, "work_mode": "Onsite", "location": "Chennai, India", "salary_range": "₹9L – ₹15L", "required_skills": "python, deep learning, pytorch, tensorflow, numpy, statistics", "preferred_skills": "nlp, computer vision, git, linux, research", "description": "Conduct reproducible deep learning experiments, benchmark neural architectures, and publish internal technical evaluations."},

    # --- Data Science & Analytics ---
    {"job_id": "JOB008", "title": "Data Scientist", "company": "FinPulse Analytics", "domain": "Data Science", "experience_level": "Mid (2-4 yrs)", "min_years": 2, "work_mode": "Hybrid", "location": "Mumbai, India", "salary_range": "₹14L – ₹24L", "required_skills": "python, machine learning, statistics, sql, pandas, scikit-learn", "preferred_skills": "xgboost, plotly, tableau, deep learning, aws", "description": "Deliver churn, credit risk, and demand forecasting models using Python, SQL, statistical hypothesis testing, and interactive visualizations."},
    {"job_id": "JOB009", "title": "Junior Data Analyst", "company": "MetricWave Retail", "domain": "Data Analytics", "experience_level": "Entry (0-2 yrs)", "min_years": 0, "work_mode": "Hybrid", "location": "Noida, India", "salary_range": "₹5L – ₹9L", "required_skills": "sql, excel, python, pandas, power bi, data visualization", "preferred_skills": "tableau, statistics, matplotlib, communication", "description": "Analyze sales and customer cohorts, build executive Power BI dashboards, and write optimized SQL queries to support business decisions."},
    {"job_id": "JOB010", "title": "Business Intelligence (BI) Developer", "company": "InsightBridge", "domain": "Data Analytics", "experience_level": "Mid (2-4 yrs)", "min_years": 2, "work_mode": "Hybrid", "location": "Gurugram, India", "salary_range": "₹10L – ₹17L", "required_skills": "sql, power bi, tableau, data modeling, excel, etl", "preferred_skills": "python, postgresql, snowflake, communication", "description": "Design enterprise KPI dashboards, semantic data models, and automated ETL reporting feeds using SQL, Power BI, and Tableau."},
    {"job_id": "JOB011", "title": "Data Engineer", "company": "StreamCore Data", "domain": "Data Engineering", "experience_level": "Mid (2-4 yrs)", "min_years": 2, "work_mode": "Remote", "location": "Remote (India)", "salary_range": "₹15L – ₹26L", "required_skills": "python, sql, etl, apache spark, airflow, postgresql", "preferred_skills": "aws, docker, snowflake, kafka, git", "description": "Architect scalable batch and streaming data pipelines using Python, PySpark, Apache Airflow, PostgreSQL, and AWS data lakes."},
    {"job_id": "JOB012", "title": "Data Science Intern / Trainee", "company": "AlphaMetrics", "domain": "Data Science", "experience_level": "Entry (0-2 yrs)", "min_years": 0, "work_mode": "Hybrid", "location": "Bengaluru, India", "salary_range": "₹4L – ₹7L", "required_skills": "python, pandas, numpy, matplotlib, scikit-learn, sql", "preferred_skills": "seaborn, plotly, streamlit, git, statistics", "description": "Clean datasets, perform exploratory data analysis, train baseline ML classifiers, and present insights via Streamlit and Jupyter notebooks."},
    {"job_id": "JOB013", "title": "Product Data Analyst", "company": "ShopSwift", "domain": "Data Analytics", "experience_level": "Mid (2-4 yrs)", "min_years": 2, "work_mode": "Hybrid", "location": "Bengaluru, India", "salary_range": "₹12L – ₹20L", "required_skills": "sql, python, statistics, a/b testing, tableau, data visualization", "preferred_skills": "power bi, pandas, communication, product management", "description": "Partner with product teams to run A/B experiments, analyze conversion funnels, and define retention metrics across web and mobile apps."},
    {"job_id": "JOB014", "title": "Senior Analytics Manager", "company": "GlobalRetail Corp", "domain": "Data Analytics", "experience_level": "Senior (4+ yrs)", "min_years": 4, "work_mode": "Hybrid", "location": "Mumbai, India", "salary_range": "₹25L – ₹40L", "required_skills": "sql, python, statistics, power bi, leadership, stakeholder management", "preferred_skills": "machine learning, tableau, agile, communication", "description": "Lead a team of analysts, translate strategic questions into analytical roadmaps, and present revenue forecasts to executive leadership."},

    # --- Full-Stack / Software Engineering ---
    {"job_id": "JOB015", "title": "Full-Stack Developer (MERN)", "company": "BuildFlow Studios", "domain": "Software Eng", "experience_level": "Mid (2-4 yrs)", "min_years": 2, "work_mode": "Hybrid", "location": "Bengaluru, India", "salary_range": "₹12L – ₹21L", "required_skills": "javascript, typescript, react, node.js, mongodb, rest api", "preferred_skills": "next.js, docker, git, tailwind css, aws", "description": "Build end-to-end SaaS features with React, TypeScript, Node.js, Express, and MongoDB, collaborating closely with designers and QA."},
    {"job_id": "JOB016", "title": "Junior Frontend Developer", "company": "PixelCraft Web", "domain": "Software Eng", "experience_level": "Entry (0-2 yrs)", "min_years": 0, "work_mode": "Hybrid", "location": "Pune, India", "salary_range": "₹5L – ₹9L", "required_skills": "html, css, javascript, react, git, responsive design", "preferred_skills": "typescript, tailwind css, next.js, rest api", "description": "Craft responsive, accessible web interfaces using React, modern JavaScript, CSS, and REST APIs in an agile product team."},
    {"job_id": "JOB017", "title": "Backend Python Developer", "company": "APIForge Systems", "domain": "Software Eng", "experience_level": "Mid (2-4 yrs)", "min_years": 2, "work_mode": "Remote", "location": "Remote (India)", "salary_range": "₹12L – ₹22L", "required_skills": "python, fastapi, django, postgresql, rest api, git", "preferred_skills": "docker, redis, aws, ci/cd, pytest", "description": "Design resilient RESTful microservices in FastAPI and Django backed by PostgreSQL, Redis caching, and automated CI/CD tests."},
    {"job_id": "JOB018", "title": "Software Engineer — Java / Spring", "company": "CoreBank Tech", "domain": "Software Eng", "experience_level": "Mid (2-4 yrs)", "min_years": 2, "work_mode": "Onsite", "location": "Chennai, India", "salary_range": "₹11L – ₹19L", "required_skills": "java, spring boot, sql, rest api, microservices, git", "preferred_skills": "docker, kubernetes, postgresql, agile, ci/cd", "description": "Develop high-throughput banking APIs and transaction services using Java, Spring Boot, microservices, and relational databases."},
    {"job_id": "JOB019", "title": "Senior Full-Stack Architect", "company": "CloudSprint SaaS", "domain": "Software Eng", "experience_level": "Senior (4+ yrs)", "min_years": 4, "work_mode": "Remote", "location": "Remote (Global)", "salary_range": "₹28L – ₹45L", "required_skills": "typescript, react, node.js, postgresql, docker, aws, system design", "preferred_skills": "next.js, kubernetes, redis, graphql, leadership", "description": "Own end-to-end platform architecture, mentor engineers, establish API standards, and drive scalability across multi-tenant web applications."},
    {"job_id": "JOB020", "title": "React & Next.js Developer", "company": "LaunchDeck", "domain": "Software Eng", "experience_level": "Mid (2-4 yrs)", "min_years": 2, "work_mode": "Remote", "location": "Remote (India)", "salary_range": "₹11L – ₹19L", "required_skills": "javascript, typescript, react, next.js, tailwind css, rest api", "preferred_skills": "node.js, git, graphql, html, css", "description": "Deliver high-performance server-rendered web applications using Next.js, TypeScript, React, and Tailwind CSS."},
    {"job_id": "JOB021", "title": "QA Automation Engineer", "company": "TestGuard Labs", "domain": "Software Eng", "experience_level": "Entry (0-2 yrs)", "min_years": 0, "work_mode": "Hybrid", "location": "Hyderabad, India", "salary_range": "₹6L – ₹11L", "required_skills": "python, selenium, pytest, rest api, git, sql", "preferred_skills": "ci/cd, docker, agile, javascript, jenkins", "description": "Write automated UI and API regression suites using Selenium, Pytest, and CI pipelines to ensure reliable product releases."},

    # --- Cloud / DevOps / Security ---
    {"job_id": "JOB022", "title": "Cloud DevOps Engineer", "company": "InfraPulse", "domain": "Cloud / DevOps", "experience_level": "Mid (2-4 yrs)", "min_years": 2, "work_mode": "Remote", "location": "Remote (India)", "salary_range": "₹15L – ₹26L", "required_skills": "aws, docker, kubernetes, terraform, ci/cd, linux", "preferred_skills": "python, github actions, jenkins, monitoring, git", "description": "Automate cloud infrastructure with Terraform, manage Kubernetes clusters on AWS, and maintain resilient CI/CD deployment workflows."},
    {"job_id": "JOB023", "title": "Junior Cloud Engineer (AWS)", "company": "SkyMesh Solutions", "domain": "Cloud / DevOps", "experience_level": "Entry (0-2 yrs)", "min_years": 0, "work_mode": "Hybrid", "location": "Pune, India", "salary_range": "₹6L – ₹11L", "required_skills": "aws, linux, docker, git, networking, python", "preferred_skills": "terraform, ci/cd, sql, monitoring, bash", "description": "Provision cloud resources, monitor uptime alerts, write automation scripts in Python/Bash, and support containerized deployments on AWS."},
    {"job_id": "JOB024", "title": "Site Reliability Engineer (SRE)", "company": "UpTimeX", "domain": "Cloud / DevOps", "experience_level": "Senior (4+ yrs)", "min_years": 4, "work_mode": "Remote", "location": "Remote (Global)", "salary_range": "₹26L – ₹42L", "required_skills": "kubernetes, docker, linux, monitoring, terraform, aws, python", "preferred_skills": "ci/cd, prometheus, grafana, system design, leadership", "description": "Drive SLO reliability, incident response automation, observability stacks, and chaos testing across distributed production services."},
    {"job_id": "JOB025", "title": "Azure Platform Engineer", "company": "EnterCloud IT", "domain": "Cloud / DevOps", "experience_level": "Mid (2-4 yrs)", "min_years": 2, "work_mode": "Hybrid", "location": "Gurugram, India", "salary_range": "₹14L – ₹23L", "required_skills": "azure, docker, kubernetes, terraform, ci/cd, linux", "preferred_skills": "python, networking, git, security, monitoring", "description": "Build secure enterprise Azure landing zones, AKS workloads, and automated infrastructure-as-code pipelines."},
    {"job_id": "JOB026", "title": "DevSecOps Engineer", "company": "ZeroTrust Shield", "domain": "Cybersecurity", "experience_level": "Mid (2-4 yrs)", "min_years": 2, "work_mode": "Hybrid", "location": "Bengaluru, India", "salary_range": "₹16L – ₹27L", "required_skills": "security, docker, kubernetes, ci/cd, linux, aws", "preferred_skills": "python, terraform, networking, penetration testing, git", "description": "Embed automated vulnerability scanning, secrets management, and container hardening directly into enterprise CI/CD pipelines."},
    {"job_id": "JOB027", "title": "SOC / Cybersecurity Analyst", "company": "CyberWatch India", "domain": "Cybersecurity", "experience_level": "Entry (0-2 yrs)", "min_years": 0, "work_mode": "Onsite", "location": "Noida, India", "salary_range": "₹6L – ₹12L", "required_skills": "security, networking, linux, monitoring, incident response, python", "preferred_skills": "aws, sql, communication, cloud security", "description": "Monitor SIEM alerts, investigate suspicious network activity, triage incidents, and document remediation playbooks."},

    # --- Mobile / Product / Design / Misc ---
    {"job_id": "JOB028", "title": "Flutter Mobile Developer", "company": "AppSpark Labs", "domain": "Mobile Dev", "experience_level": "Entry (0-2 yrs)", "min_years": 0, "work_mode": "Hybrid", "location": "Ahmedabad, India", "salary_range": "₹6L – ₹12L", "required_skills": "flutter, dart, rest api, git, mobile development, firebase", "preferred_skills": "ui/ux, agile, android, ios, testing", "description": "Develop cross-platform Android and iOS applications using Flutter, Dart, Firebase, and RESTful APIs."},
    {"job_id": "JOB029", "title": "Android Developer (Kotlin)", "company": "Mobify Digital", "domain": "Mobile Dev", "experience_level": "Mid (2-4 yrs)", "min_years": 2, "work_mode": "Hybrid", "location": "Bengaluru, India", "salary_range": "₹12L – ₹20L", "required_skills": "kotlin, android, java, rest api, git, mobile development", "preferred_skills": "firebase, ci/cd, ui/ux, testing, agile", "description": "Build modern Jetpack Compose Android apps with offline caching, clean architecture, and automated unit tests."},
    {"job_id": "JOB030", "title": "Technical Product Manager (AI)", "company": "NovaProd AI", "domain": "Product", "experience_level": "Mid (2-4 yrs)", "min_years": 2, "work_mode": "Hybrid", "location": "Bengaluru, India", "salary_range": "₹18L – ₹32L", "required_skills": "product management, agile, sql, communication, stakeholder management, data visualization", "preferred_skills": "machine learning, generative ai, a/b testing, python, leadership", "description": "Define AI product roadmaps, align engineering and data science teams, prioritize user stories, and track adoption KPIs."},
    {"job_id": "JOB031", "title": "UI/UX Product Designer", "company": "DesignLoop", "domain": "Design", "experience_level": "Entry (0-2 yrs)", "min_years": 0, "work_mode": "Remote", "location": "Remote (India)", "salary_range": "₹6L – ₹12L", "required_skills": "figma, ui/ux, wireframing, prototyping, user research, communication", "preferred_skills": "html, css, responsive design, agile", "description": "Create intuitive web and mobile user journeys, interactive Figma prototypes, and cohesive design systems."},
    {"job_id": "JOB032", "title": "Solutions Architect (AI & Cloud)", "company": "Vertex Enterprise", "domain": "Cloud / DevOps", "experience_level": "Senior (4+ yrs)", "min_years": 4, "work_mode": "Hybrid", "location": "Mumbai, India", "salary_range": "₹28L – ₹48L", "required_skills": "aws, system design, python, docker, kubernetes, communication, leadership", "preferred_skills": "generative ai, rag, azure, terraform, security", "description": "Partner with enterprise clients to architect secure, scalable cloud and Generative AI solutions from discovery to production."},
    {"job_id": "JOB033", "title": "Database Administrator (PostgreSQL)", "company": "DataVault Systems", "domain": "Data Engineering", "experience_level": "Mid (2-4 yrs)", "min_years": 2, "work_mode": "Onsite", "location": "Hyderabad, India", "salary_range": "₹10L – ₹17L", "required_skills": "sql, postgresql, linux, monitoring, backup, data modeling", "preferred_skills": "mysql, mongodb, aws, python, security", "description": "Optimize query performance, manage replication and disaster recovery, and enforce database security across PostgreSQL clusters."},
    {"job_id": "JOB034", "title": "Python Automation Developer", "company": "FlowBotics", "domain": "Software Eng", "experience_level": "Entry (0-2 yrs)", "min_years": 0, "work_mode": "Remote", "location": "Remote (India)", "salary_range": "₹5L – ₹10L", "required_skills": "python, pandas, rest api, sql, git, automation", "preferred_skills": "selenium, streamlit, docker, excel, linux", "description": "Automate internal business workflows, API integrations, and Excel/CSV report generation using Python and Pandas."},
    {"job_id": "JOB035", "title": "Technical Writer — AI & Developer Docs", "company": "DocuForge", "domain": "Product", "experience_level": "Entry (0-2 yrs)", "min_years": 0, "work_mode": "Remote", "location": "Remote (Global)", "salary_range": "₹6L – ₹11L", "required_skills": "communication, technical writing, git, rest api, markdown, python", "preferred_skills": "generative ai, docker, html, product management", "description": "Author crisp API tutorials, SDK quickstarts, and architecture guides for developer tools and AI platforms."},
]

SAMPLE_RESUMES = {
    "data_ml_resume.pdf": {
        "name": "AARAV SHARMA",
        "headline": "Aspiring Machine Learning & Generative AI Engineer",
        "contact": "aarav.sharma@email.com  |  +91-9876543210  |  github.com/aaravsharma  |  linkedin.com/in/aaravsharma",
        "sections": [
            ("PROFESSIONAL SUMMARY", [
                "Results-driven Computer Science graduate with 1.5 years of hands-on experience building machine learning models, Retrieval-Augmented Generation (RAG) apps, and interactive analytics dashboards in Python, Scikit-learn, Pandas, and Streamlit. Passionate about shipping measurable AI solutions."
            ]),
            ("TECHNICAL SKILLS", [
                "Programming & Data: Python, SQL, Pandas, NumPy, Matplotlib, Seaborn, Plotly, Excel",
                "AI / ML & GenAI: Machine Learning, Scikit-learn, Deep Learning, NLP, Generative AI, RAG, Prompt Engineering, Streamlit, Statistics",
                "Tools & Cloud: Git, REST API, FastAPI, PostgreSQL, Docker (basics), Jupyter Notebooks"
            ]),
            ("EXPERIENCE", [
                "Machine Learning Intern — DataPulse Labs (Jun 2025 – Present)",
                "• Built a customer churn classification pipeline using Scikit-learn and Pandas, improving F1-score by 14% across 25,000+ records.",
                "• Developed an internal PDF Question Answering chatbot using Hybrid RAG (TF-IDF + BM25), reducing document lookup time by 45%.",
                "• Automated weekly KPI reporting dashboards in Plotly and SQL, saving analysts 8 hours per week."
            ]),
            ("PROJECTS", [
                "Student Performance Prediction System — Python, Scikit-learn, Streamlit",
                "• Trained and benchmarked 4 regression models achieving R² = 0.84 and MAE = 3.82 marks with interactive risk recommendations.",
                "AI Resume Analyzer Prototype — Python, pypdf, NLP",
                "• Engineered keyword-based ATS scoring and skill-gap detection over 35+ sample technology job roles."
            ]),
            ("EDUCATION", [
                "B.Tech in Computer Science & Engineering — 2025  |  CGPA: 8.6 / 10"
            ]),
            ("CERTIFICATIONS", [
                "• Machine Learning Specialization (Coursera)",
                "• Google Cloud Generative AI Fundamentals"
            ]),
        ],
    },
    "fullstack_resume.pdf": {
        "name": "PRIYA NAIR",
        "headline": "Full-Stack Software Engineer (React, TypeScript, Node.js)",
        "contact": "priya.nair@email.com  |  +91-9123456789  |  github.com/priyanair  |  linkedin.com/in/priyanair",
        "sections": [
            ("PROFESSIONAL SUMMARY", [
                "Full-Stack Developer with 3 years of experience architecting responsive SaaS web applications using React, TypeScript, Next.js, Node.js, and MongoDB/PostgreSQL. Strong focus on clean REST APIs, performance optimization, and agile delivery."
            ]),
            ("TECHNICAL SKILLS", [
                "Frontend: JavaScript, TypeScript, React, Next.js, HTML, CSS, Tailwind CSS, Responsive Design",
                "Backend & DB: Node.js, REST API, GraphQL, MongoDB, PostgreSQL, Redis, SQL",
                "DevOps & Tools: Git, Docker, AWS, CI/CD, Agile, Testing, Communication"
            ]),
            ("EXPERIENCE", [
                "Software Engineer — CloudDeck Technologies (Jul 2023 – Present)",
                "• Built and launched 12+ customer-facing React/TypeScript modules serving 40,000+ monthly active users.",
                "• Optimized Node.js REST API endpoints and PostgreSQL queries, cutting p95 latency by 38%.",
                "• Implemented automated CI/CD checks in GitHub Actions, lowering production regression bugs by 30%."
            ]),
            ("PROJECTS", [
                "TeamFlow SaaS Workspace — Next.js, TypeScript, MongoDB, Tailwind CSS",
                "• Designed real-time Kanban boards with role-based access control and webhook integrations."
            ]),
            ("EDUCATION", [
                "B.E. in Information Technology — 2023  |  First Class with Distinction"
            ]),
        ],
    },
    "cloud_devops_resume.pdf": {
        "name": "ROHAN VERMA",
        "headline": "Cloud & DevOps Engineer (AWS, Kubernetes, Terraform)",
        "contact": "rohan.verma@email.com  |  +91-9988776655  |  github.com/rohanverma  |  linkedin.com/in/rohanverma",
        "sections": [
            ("PROFESSIONAL SUMMARY", [
                "Cloud DevOps Engineer with 3.5 years of experience automating AWS infrastructure, managing production Kubernetes clusters, and hardening CI/CD pipelines with Terraform, Docker, Linux, and Python."
            ]),
            ("TECHNICAL SKILLS", [
                "Cloud & Containers: AWS, Docker, Kubernetes, Terraform, Linux, Networking",
                "Automation & CI/CD: CI/CD, GitHub Actions, Jenkins, Python, Bash, Git, Monitoring, Grafana, Prometheus",
                "Security & Reliability: Security, Incident Response, System Design, Communication, Leadership"
            ]),
            ("EXPERIENCE", [
                "DevOps Engineer — ScaleGrid Systems (Apr 2023 – Present)",
                "• Migrated 18 legacy microservices to Docker and AWS EKS (Kubernetes), improving uptime to 99.95%.",
                "• Automated multi-region VPC and RDS provisioning using Terraform, reducing environment setup time from 3 days to 20 minutes.",
                "• Deployed Prometheus and Grafana observability dashboards reducing mean time to recovery (MTTR) by 42%."
            ]),
            ("EDUCATION", [
                "B.Tech in Electronics & Computer Engineering — 2022"
            ]),
            ("CERTIFICATIONS", [
                "• AWS Certified Solutions Architect – Associate",
                "• Certified Kubernetes Administrator (CKA)"
            ]),
        ],
    },
}


def write_resume_pdf(out_path: Path, data: Dict) -> None:
    doc = SimpleDocTemplate(
        str(out_path),
        pagesize=A4,
        leftMargin=0.65 * inch,
        rightMargin=0.65 * inch,
        topMargin=0.58 * inch,
        bottomMargin=0.55 * inch,
    )
    name_st = ParagraphStyle("n", fontName="Helvetica-Bold", fontSize=18, textColor=colors.HexColor("#064E3B"), spaceAfter=2, leading=21)
    head_st = ParagraphStyle("h", fontName="Helvetica-Bold", fontSize=10.5, textColor=colors.HexColor("#047857"), spaceAfter=3, leading=13)
    cnt_st = ParagraphStyle("c", fontName="Helvetica", fontSize=8.6, textColor=colors.HexColor("#475569"), spaceAfter=8, leading=11)
    sec_st = ParagraphStyle("s", fontName="Helvetica-Bold", fontSize=10.2, textColor=colors.HexColor("#064E3B"), spaceBefore=9, spaceAfter=3, leading=13)
    body_st = ParagraphStyle("b", fontName="Helvetica", fontSize=9.2, textColor=colors.HexColor("#1E293B"), spaceAfter=3, leading=13.2)

    story = [
        Paragraph(data["name"], name_st),
        Paragraph(data["headline"], head_st),
        Paragraph(data["contact"], cnt_st),
        HRFlowable(width="100%", thickness=1.2, color=colors.HexColor("#047857"), spaceAfter=5),
    ]
    for sec_title, lines in data["sections"]:
        story.append(Paragraph(sec_title, sec_st))
        story.append(HRFlowable(width="100%", thickness=0.4, color=colors.HexColor("#A7F3D0"), spaceAfter=3))
        for ln in lines:
            story.append(Paragraph(ln, body_st))
        story.append(Spacer(1, 0.04 * inch))

    doc.build(story)


def generate_all() -> None:
    df = pd.DataFrame(JOBS_DATA)
    df.to_csv(JOBS_CSV, index=False)
    print(f"Saved {len(df)} jobs to {JOBS_CSV}")

    SAMPLE_DIR.mkdir(parents=True, exist_ok=True)
    for fname, rdata in SAMPLE_RESUMES.items():
        path = SAMPLE_DIR / fname
        write_resume_pdf(path, rdata)
        print(f"Generated sample resume: {path} ({path.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    generate_all()
