# Adaptive Learning Engine

An AI-powered backend + frontend that turns resumes and job descriptions into an adaptive, prerequisite-aware training roadmap.

## Problem Statement
Corporate onboarding often relies on static training plans that don’t reflect a candidate’s existing strengths or the exact requirements of a role. This leads to inefficient learning time, missed skill gaps, and slower ramp-up to productivity.

## Solution Overview
The Adaptive Learning Engine uses an LLM to parse your resume and the job description into structured skill signals. It computes a skill-gap report, models prerequisites in a knowledge graph, and produces a personalized learning pathway (ordered correctly by dependencies).

## What's New (Latest Update)
- **AI Learning Assistant Chatbot** (`POST /chatbot`) grounded on your roadmap and gap analysis.
- **Multi-Domain Support** (`IT`, `Sales`, `Healthcare`) with automatic domain detection from JD.
- **Smart Notifications** (`GET /notifications/me`) for inactivity, readiness, and achievement alerts.
- **Skill Importance Ranking** (`GET /skill-importance/me`) with explainable 0-100 priorities.
- **Download Report** (PDF) including roadmap + skill-gap chart.

## Architecture
1. **LLM parsing**: Extract skills (name, level, category) from the resume and the job description via Groq.
2. **Skill gap engine**: Compare extracted resume skills vs required job skills to identify missing/partial/present items.
3. **Knowledge graph**: Build a directed prerequisite graph and derive a learning order using topological sorting.
4. **Personalized pathway**: Generate a week-by-week roadmap with priority and reasoning trace.

## Tech Stack

| Component | Technology | Purpose |
|---|---|---|
| Backend | FastAPI | REST API for document analysis and roadmap generation |
| LLM | Groq (Llama family models) | Skill extraction, MCQ/coding generation, roadmap Q&A |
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
   - `python -m uvicorn main:app --reload --host 127.0.0.1 --port 8004`
6. **Open the frontend**
   - Open `index.html` in your browser

## API Endpoints (Core)
- `POST /signup` - create account
- `POST /login` - authenticate and get JWT
- `POST /analyze` - resume + JD analysis and roadmap generation
- `GET /my-roadmaps` - roadmap history
- `GET /roadmap/{roadmap_id}` - specific roadmap
- `POST /chatbot` - roadmap-aware AI mentor assistant
- `GET /notifications/{user_id}` - smart notifications (`/notifications/me`)
- `GET /skill-importance/{user_id}` - ranked skill importance (`/skill-importance/me`)

## Domain Scalability
- Automatic JD domain detection via keyword scoring.
- Domain-aware skill catalogs prevent mixed-domain recommendations.
- Current supported domains:
  - `IT`
  - `Sales`
  - `Healthcare`
- Easily extensible by editing `domain_support.py`.

## Skill Importance Ranking Logic
Importance is explainable and deterministic (no random scoring):
- **Required level weight** (strongest factor)
- **Gap score weight** (higher gap = higher priority)
- **Category criticality hint** (small boost by category type)
- Scores are normalized to **0-100**, sorted descending, and labeled:
  - **High Priority**: `>= 80`
  - **Medium Priority**: `60-79`
  - **Low Priority**: `< 60`

## Smart Notification Rules
- **Inactivity**: no completed step in `2+ days`
- **Readiness**: completion `>= 80%`
- **Achievement**: multiple completed steps in a short period
- Response includes severity, timestamp, and relative time text.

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

