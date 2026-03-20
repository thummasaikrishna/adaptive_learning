# Adaptive Learning Engine

An AI-powered backend + frontend that turns resumes and job descriptions into an adaptive, prerequisite-aware training roadmap.

## Problem Statement
Corporate onboarding often relies on static training plans that don’t reflect a candidate’s existing strengths or the exact requirements of a role. This leads to inefficient learning time, missed skill gaps, and slower ramp-up to productivity.

## Solution Overview
The Adaptive Learning Engine uses an LLM to parse your resume and the job description into structured skill signals. It then computes a skill gap report, models prerequisites in a knowledge graph, and produces a personalized learning pathway (ordered correctly by dependencies).

## Architecture
1. **LLM parsing**: Extract skills (name, level, category) from the resume and the job description via Groq.
2. **Skill gap engine**: Compare extracted resume skills vs required job skills to identify missing/partial/present items.
3. **Knowledge graph**: Build a directed prerequisite graph and derive a learning order using topological sorting.
4. **Personalized pathway**: Generate a week-by-week roadmap with priority and reasoning trace.

## Tech Stack

| Component | Technology | Purpose |
|---|---|---|
| Backend | FastAPI | REST API for document analysis and roadmap generation |
| LLM | Groq (Mixtral 8x7b) | Skill extraction from resume/JD into structured JSON |
| Skill Graph | NetworkX | Prerequisite graph + topological learning order |
| Frontend | HTML/CSS/JS | Drag-and-drop UI + chart + roadmap rendering |
| PDF Parsing | pdfplumber | Extract text from uploaded PDFs |

## Dependencies
Install via `requirements.txt`:
- `fastapi`
- `uvicorn`
- `groq`
- `pdfplumber`
- `networkx`
- `python-multipart`
- `python-dotenv`
- `requests`
- `motor`
- `python-jose`
- `bcrypt`

## Setup Instructions

1. **Clone the repo**
2. **Create and activate a virtual environment**
   - `python -m venv venv`
   - `.\venv\Scripts\Activate.ps1` (PowerShell)
3. **Install dependencies**
   - `pip install -r requirements.txt`
4. **Create your `.env`**
   - Add:
     - `GROQ_API_KEY=your_key_here`
     - `JWT_SECRET_KEY=choose_a_secret`
     - `MONGODB_URI=...` (or keep default for demo)
     - `MONGODB_DB_NAME=adaptive_learning_engine`
5. **Run the backend**
   - `uvicorn main:app --reload --port 8004`
6. **Open the frontend**
   - Open `index.html` in your browser

## How it Works (Adaptive Pathing Algorithm)
1. **Extract resume skills**: Call Groq to return valid JSON with skill `name`, `level` (0–1), and `category`.
2. **Extract job-description skills**: Call Groq again using the JD text.
3. **Compute skill gaps**:
   - `missing`: required skills absent from resume extraction
   - `partial`: skills present but resume `level` is below required `level` by a threshold (currently `0.2`)
   - `present`: resume `level` meets/clears the required `level`
   - Each missing/partial skill receives a `gap_score` that drives prioritization in the roadmap.
4. **Build the prerequisite graph**: Create a directed graph where edges go from prerequisite → skill.
5. **Generate learning order**:
   - For each target skill (missing/partial), collect **all recursive prerequisites** using `nx.ancestors()`.
   - Remove prerequisites the candidate already knows.
   - Run `nx.topological_sort()` on the induced subgraph to ensure correct learning sequence.
6. **Schedule into weeks**: 2 skills per week, assign priority by `gap_score`.
7. **Return a roadmap with reasoning trace**: Each item includes “why” it was included.

## Datasets Used
- **O*NET taxonomy** for skill normalization (mapping extracted skills into consistent categories).
- **Kaggle resume dataset** for testing end-to-end extraction and roadmap generation.

## Evaluation Metrics
- **Skill match accuracy**: How accurately extracted resume skills align to required JD skills.
- **Training time reduction estimate**: Whether the generated pathway reduces the number of irrelevant topics compared to baseline onboarding.

## Team
Add your team members here.

