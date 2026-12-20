# 💼 AI Resume Analyzer & Job Recommendation System

A **Generative AI / NLP** Streamlit web application built for **Topic #9** (*GenAI: AI Resume Analyzer and Job Recommendation System*) from the *AI Project Submission Guidelines*, using **Google Antigravity**.

Upload any **PDF/TXT resume** (or test 3 built-in sample resumes) to get a transparent **0–100 ATS Readiness Score**, categorized **80+ skill extraction**, **ranked job recommendations** from 35 tech/AI/data roles, a **Custom Job Description (JD) Matcher**, a **30-Day Upskilling Roadmap**, and **optional Google Gemini / OpenAI deep resume critique**!

---

## 📂 Mandatory Submission Files

| # | Requirement | File(s) in This Repository |
|---|---|---|
| 1 | **Code File** | [`app.py`](app.py) (Streamlit Studio UI), [`resume_builder.py`](resume_builder.py) (3-template PDF creator), [`analyzer_engine.py`](analyzer_engine.py) (NLP & Hybrid Matcher), [`evaluate_recommender.py`](evaluate_recommender.py), [`generate_dataset.py`](generate_dataset.py) |
| 2 | **Dataset** | [`jobs_dataset.csv`](jobs_dataset.csv) (35 job postings across 10 domains) + 3 sample resumes in `sample_resumes/` |
| 3 | **Requirements File** | [`requirements.txt`](requirements.txt) |
| 4 | **Project Report PDF** | [`Project_Report.pdf`](Project_Report.pdf) (overview, metrics, charts & 4 live UI screenshots) |

---

## ✨ Key Features

- **Upload, Create & Download Resumes:**
  - **Upload** any `PDF` or `TXT` resume (or paste raw text / test 3 built-in sample resumes).
  - **Create** an ATS-friendly resume in the interactive **Create resume** studio with **3 PDF templates** (*Modern Emerald*, *Executive Navy*, *Minimal Slate*), one-click **Auto-draft summary**, live ATS score, and live preview.
  - **Download** any active or newly created resume instantly as **PDF**, **Markdown**, or **TXT** (plus download sample resumes and job recommendation reports as CSV/JSON).
- **Modern Streamlit 1.68 Design:** Native dark slate contrast sidebar, crisp white canvas, emerald brand tokens, Material Symbols icons, bordered KPI metrics, pills, and segmented controls.
- **Transparent 5-Pillar ATS Score (0–100):** Evaluates Section Completeness (`25`), Skills Breadth (`25`), Quantified Impact Metrics (`20`), Action Verbs (`15`), and Contact & Length (`15`).
- **80+ Skill Extraction Taxonomy:** Categorizes detected skills across AI/ML/GenAI, Data & Analytics, Programming & Web, Databases, Cloud/DevOps/Security, and Product/Soft Skills.
- **Hybrid Job Recommendation Engine:** Ranks roles using `0.52 × Skill Overlap + 0.36 × TF-IDF Cosine Similarity + 0.12 × Experience Fit`, displaying matched vs. missing skills and exportable CSV/JSON reports.
- **Custom JD Matcher & 30-Day Roadmap:** Paste any real job description to see Resume-vs-JD match %, missing keywords, and hands-on learning actions.
- **Dual Critique Modes:** Works **100% offline with zero API key** using the built-in rubric, or plug in a **Google Gemini (`gemini-2.5-flash`)** or **OpenAI (`gpt-4o-mini`)** key for tailored bullet rewrites and cover-letter openers.

---

## 🚀 How to Run Step by Step

```powershell
# 1. Create & activate a virtual environment
python -m venv .venv
.venv\Scripts\activate      # Windows
# source .venv/bin/activate # macOS / Linux

# 2. Install dependencies
pip install -r requirements.txt

# 3. Launch the Streamlit app
streamlit run app.py
```

Open **`http://localhost:8501`** in your browser!

---

## 🧰 Technologies Used

- **Language:** Python 3
- **PDF Parsing:** `pypdf`
- **NLP & Matching:** Scikit-learn (`TfidfVectorizer`, cosine similarity), regex + 80+ skill taxonomy, Pandas, NumPy
- **Optional LLMs:** Google Gemini 2.5 Flash / OpenAI GPT-4o-mini (`requests`)
- **Visualization:** Plotly, Matplotlib, Seaborn
- **Web App:** Streamlit
- **Report PDF:** ReportLab, Pillow
- **AI Coding Tool:** Google Antigravity

---

## ☁️ GitHub Submission Steps

1. Create a **Public** repository named `ai-resume-analyzer` on GitHub.
2. Upload all files from this folder (include `app.py`, `analyzer_engine.py`, `jobs_dataset.csv`, `requirements.txt`, `Project_Report.pdf`, and `sample_resumes/` — do **not** upload `.venv/`).
3. Copy your public repository URL for evaluation.
