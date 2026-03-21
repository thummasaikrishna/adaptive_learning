from dotenv import load_dotenv

# Load environment variables as early as possible (before other imports).
load_dotenv()

from datetime import datetime, timedelta, timezone
from typing import Any
import os
import uuid

import io

import pdfplumber
import uvicorn
import smtplib
from email.message import EmailMessage
from fastapi import Depends, FastAPI, File, HTTPException, UploadFile, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from groq import Groq
from jose import JWTError, jwt
from motor.motor_asyncio import AsyncIOMotorClient, AsyncIOMotorDatabase
import bcrypt
from pydantic import BaseModel

from knowledge_graph import generate_learning_path
from models import AssessmentModel, RoadmapModel, UserModel
from domain_support import (
    DOMAIN_SKILL_DATASET,
    detect_domain_from_jd,
    filter_skills_by_domain,
    infer_jd_skills_from_text_for_domain,
)
from skill_extractor import compute_skill_gap, extract_skills
from mcq_generator import generate_mcqs
from coding_generator import generate_coding_questions

app = FastAPI(title="Adaptive Learning Engine v1.0")
mongo_client: AsyncIOMotorClient | None = None
mongo_db: AsyncIOMotorDatabase | None = None
mongo_ready = False

# Fallback store used only when MongoDB is unavailable.
# This prevents the frontend from appearing "stuck" during hackathon demos.
_mem_users_by_id: dict[str, dict[str, Any]] = {}
_mem_users_by_email: dict[str, dict[str, Any]] = {}
_mem_roadmaps: list[dict[str, Any]] = []
_mem_assessments: list[dict[str, Any]] = []
_mem_mcq_sessions: dict[str, dict[str, Any]] = {}
_mem_badges: list[dict[str, Any]] = []
_mem_coding_sessions: dict[str, dict[str, Any]] = {}

# Allow ALL origins/methods/headers for hackathon-friendly frontend integration.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

MONGODB_URI = os.getenv("MONGODB_URI", "mongodb://localhost:27017")
MONGODB_DB_NAME = os.getenv("MONGODB_DB_NAME", "adaptive_learning_engine")
JWT_SECRET_KEY = os.getenv("JWT_SECRET_KEY", "change-this-in-production")
JWT_ALGORITHM = "HS256"
ACCESS_TOKEN_EXPIRE_MINUTES = int(os.getenv("ACCESS_TOKEN_EXPIRE_MINUTES", "1440"))
MCQ_DURATION_MINUTES = int(os.getenv("MCQ_DURATION_MINUTES", "20"))
MCQ_PASS_THRESHOLD = float(os.getenv("MCQ_PASS_THRESHOLD", "0.7"))  # 0-1
bearer_scheme = HTTPBearer()

CODING_DURATION_MINUTES = int(os.getenv("CODING_DURATION_MINUTES", "60"))
MAX_CODE_LINES = int(os.getenv("MAX_CODE_LINES", "500"))

EMAIL_TO_MANAGER = os.getenv("EMAIL_TO_MANAGER", "defencenews26@gmail.com")
APP_PUBLIC_BASE_URL = os.getenv("APP_PUBLIC_BASE_URL", "http://127.0.0.1:8004")

CHATBOT_MODEL_CANDIDATES = [
    "llama-3.3-70b-versatile",
    "llama-3.1-8b-instant",
]


class SignupRequest(BaseModel):
    email: str
    password: str
    name: str = "Anonymous User"


class LoginRequest(BaseModel):
    email: str
    password: str


class TokenResponse(BaseModel):
    access_token: str
    token_type: str = "bearer"


@app.on_event("startup")
async def startup_event() -> None:
    global mongo_client, mongo_db, mongo_ready
    try:
        mongo_client = AsyncIOMotorClient(MONGODB_URI, serverSelectionTimeoutMS=3000)
        mongo_db = mongo_client[MONGODB_DB_NAME]
        await mongo_db.command("ping")
        mongo_ready = True
    except Exception:
        mongo_client = None
        mongo_db = None
        mongo_ready = False


@app.on_event("shutdown")
async def shutdown_event() -> None:
    global mongo_client, mongo_ready
    if mongo_client is not None:
        mongo_client.close()
    mongo_ready = False


def _get_collection(name: str):
    if not mongo_ready or mongo_db is None:
        # For in-memory fallback, we avoid calling _get_collection in auth/code paths.
        raise HTTPException(
            status_code=503,
            detail="MongoDB is not connected. Enable MongoDB or rely on in-memory fallback by calling auth endpoints first.",
        )
    return mongo_db[name]


async def _get_user_by_email(email: str) -> dict[str, Any] | None:
    if not mongo_ready:
        return _mem_users_by_email.get(email)
    users_col = _get_collection("users")
    return await users_col.find_one({"email": email})


async def _get_user_by_id(user_id: str) -> dict[str, Any] | None:
    if not mongo_ready:
        return _mem_users_by_id.get(user_id)
    users_col = _get_collection("users")
    return await users_col.find_one({"user_id": user_id})


def _hash_password(password: str) -> str:
    # bcrypt enforces a 72-byte limit internally; we still use UTF-8 encoding.
    salt = bcrypt.gensalt()
    hashed = bcrypt.hashpw(password.encode("utf-8"), salt)
    # Store as text for JSON/Mongo friendliness.
    return hashed.decode("utf-8")


def _verify_password(password: str, password_hash: str) -> bool:
    return bcrypt.checkpw(password.encode("utf-8"), password_hash.encode("utf-8"))


def _create_access_token(user_id: str, email: str) -> str:
    now = datetime.now(timezone.utc)
    expire = now.timestamp() + (ACCESS_TOKEN_EXPIRE_MINUTES * 60)
    payload = {
        "sub": user_id,
        "email": email,
        "iat": int(now.timestamp()),
        "exp": int(expire),
    }
    return jwt.encode(payload, JWT_SECRET_KEY, algorithm=JWT_ALGORITHM)


async def get_current_user(
    credentials: HTTPAuthorizationCredentials = Depends(bearer_scheme),
) -> dict[str, Any]:
    auth_error = HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail="Invalid or expired token.",
    )
    try:
        payload = jwt.decode(credentials.credentials, JWT_SECRET_KEY, algorithms=[JWT_ALGORITHM])
        user_id = str(payload.get("sub", ""))
        if not user_id:
            raise auth_error
    except JWTError:
        raise auth_error

    user = await _get_user_by_id(user_id)
    if not user:
        raise auth_error
    return user


@app.post("/signup", response_model=TokenResponse)
async def signup(payload: SignupRequest) -> TokenResponse:
    try:
        if len(payload.password) < 8:
            raise HTTPException(status_code=400, detail="Password must be at least 8 characters.")

        existing = await _get_user_by_email(str(payload.email))
        if existing:
            raise HTTPException(status_code=409, detail="Email already registered.")

        now = datetime.now(timezone.utc)
        user = UserModel(
            user_id=str(uuid.uuid4()),
            email=str(payload.email),
            name=payload.name,
            password_hash=_hash_password(payload.password),
            created_at=now,
            updated_at=now,
        )
        if not mongo_ready:
            _mem_users_by_id[user.user_id] = user.model_dump()
            _mem_users_by_email[user.email] = user.model_dump()
        else:
            users_col = _get_collection("users")
            await users_col.insert_one(user.model_dump())

        token = _create_access_token(user.user_id, user.email)
        return TokenResponse(access_token=token)
    except HTTPException:
        raise
    except Exception as e:
        # Ensure the frontend receives the real root cause.
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/login", response_model=TokenResponse)
async def login(payload: LoginRequest) -> TokenResponse:
    try:
        user = await _get_user_by_email(str(payload.email))
        if not user:
            raise HTTPException(status_code=401, detail="Invalid email or password.")

        password_hash = str(user.get("password_hash", ""))
        if not password_hash or not _verify_password(payload.password, password_hash):
            raise HTTPException(status_code=401, detail="Invalid email or password.")

        token = _create_access_token(str(user["user_id"]), str(user["email"]))
        return TokenResponse(access_token=token)
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


def extract_text_from_file(file_bytes: bytes, filename: str) -> str:
    """
    Extract text from uploaded resume / job-description documents.

    - PDFs: uses pdfplumber and concatenates extracted page text.
    - TXT: decodes bytes as UTF-8.
    """
    safe_name = (filename or "").lower()
    if safe_name.endswith(".pdf"):
        with pdfplumber.open(io.BytesIO(file_bytes)) as pdf:
            pages_text = []
            for page in pdf.pages:
                pages_text.append(page.extract_text() or "")
            return "\n".join(pages_text).strip()

    if safe_name.endswith(".txt"):
        return file_bytes.decode("utf-8", errors="ignore").strip()

    return ""


@app.post("/analyze")
async def analyze(
    resume: UploadFile = File(...),
    job_description: UploadFile = File(...),
    current_user: dict[str, Any] = Depends(get_current_user),
) -> dict[str, Any]:
    """
    Upload resume + job description.

    Returns:
      - resume_skills
      - required_skills
      - gap_analysis
      - learning_pathway
      - summary stats (weeks, pathway length, present skills count)
    """
    try:
        resume_bytes = await resume.read()
        jd_bytes = await job_description.read()

        resume_text = extract_text_from_file(resume_bytes, resume.filename or "resume")
        jd_text = extract_text_from_file(jd_bytes, job_description.filename or "job_description")

        domain_info = detect_domain_from_jd(jd_text)
        detected_domain = str(domain_info.get("domain", "IT"))
        domain_confidence = float(domain_info.get("confidence", 0.0))

        resume_skills_raw = extract_skills(resume_text, source="resume")
        jd_skills_raw = extract_skills(jd_text, source="job description")

        # Domain guardrail: prevent mixed-domain analysis by filtering to the detected domain skill set.
        resume_skills = filter_skills_by_domain(resume_skills_raw, detected_domain)
        jd_skills = filter_skills_by_domain(jd_skills_raw, detected_domain)
        if not jd_skills:
            jd_skills = infer_jd_skills_from_text_for_domain(jd_text, detected_domain)

        gap_analysis = compute_skill_gap(resume_skills, jd_skills)

        known_skills = [s.get("name") for s in resume_skills if isinstance(s, dict) and s.get("name")]
        known_skills = [str(x) for x in known_skills]

        learning_pathway = generate_learning_path(gap_analysis=gap_analysis, known_skills=known_skills)

        required_skills = [
            x.get("skill")
            for x in (gap_analysis.get("missing", []) + gap_analysis.get("partial", []))
            if isinstance(x, dict) and x.get("skill")
        ]

        skills_present = len(gap_analysis.get("present", []))
        total_weeks = max((item.get("week", 0) for item in learning_pathway), default=0)
        summary = {
            "total_weeks": total_weeks,
            "skills_to_learn": len(learning_pathway),
            "skills_present": skills_present,
        }

        user_id = str(current_user.get("user_id", ""))
        if not user_id:
            raise HTTPException(status_code=401, detail="Unauthorized.")

        roadmap = RoadmapModel(
            roadmap_id=str(uuid.uuid4()),
            user_id=user_id,
            detected_domain=detected_domain,
            domain_confidence=domain_confidence,
            resume_filename=resume.filename or "resume",
            job_description_filename=job_description.filename or "job_description",
            resume_skills=resume_skills,
            required_skills=required_skills,
            gap_analysis=gap_analysis,
            learning_pathway=learning_pathway,
            summary=summary,
        )
        if not mongo_ready:
            _mem_roadmaps.append(roadmap.model_dump())
        else:
            roadmaps_col = _get_collection("roadmaps")
            await roadmaps_col.insert_one(roadmap.model_dump())

        missing_skills = gap_analysis.get("missing", [])
        assessment = AssessmentModel(
            assessment_id=str(uuid.uuid4()),
            user_id=user_id,
            roadmap_id=roadmap.roadmap_id,
            summary=summary,
            missing_count=len(missing_skills),
            partial_count=len(gap_analysis.get("partial", [])),
            present_count=len(gap_analysis.get("present", [])),
            top_missing_skills=[x.get("skill", "") for x in missing_skills[:5] if isinstance(x, dict)],
        )
        if not mongo_ready:
            _mem_assessments.append({**assessment.model_dump(), "assessment_type": "roadmap"})
            # Compute last 5 roadmap summaries for this user.
            prev = [
                a
                for a in _mem_assessments
                if a.get("user_id") == user_id and a.get("assessment_type", "roadmap") == "roadmap"
            ]
            prev.sort(key=lambda x: x.get("created_at", datetime.fromtimestamp(0, tz=timezone.utc)), reverse=True)
            previous_assessments = [
                {
                    "assessment_id": a.get("assessment_id"),
                    "summary": a.get("summary"),
                    "created_at": a.get("created_at"),
                }
                for a in prev[:5]
            ]
        else:
            assessments_col = _get_collection("assessments")
            await assessments_col.insert_one({**assessment.model_dump(), "assessment_type": "roadmap"})

            previous_assessments_cursor = assessments_col.find(
                {
                    "user_id": user_id,
                    "$or": [{"assessment_type": "roadmap"}, {"assessment_type": {"$exists": False}}],
                },
                {"_id": 0, "assessment_id": 1, "summary": 1, "created_at": 1},
            ).sort("created_at", -1).limit(5)
            previous_assessments = await previous_assessments_cursor.to_list(length=5)

        return {
            "detected_domain": detected_domain,
            "domain_confidence": domain_confidence,
            "domain_skill_dataset": DOMAIN_SKILL_DATASET.get(detected_domain, []),
            "resume_skills": resume_skills,
            "required_skills": required_skills,
            "gap_analysis": gap_analysis,
            "learning_pathway": learning_pathway,
            "summary": summary,
            "db_records": {
                "user_id": user_id,
                "roadmap_id": roadmap.roadmap_id,
                "assessment_id": assessment.assessment_id,
            },
            "previous_assessments_summary": previous_assessments,
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Analysis failed: {e}")


@app.get("/my-roadmaps")
async def my_roadmaps(current_user: dict[str, Any] = Depends(get_current_user)) -> dict[str, Any]:
    user_id = str(current_user.get("user_id", ""))
    if not user_id:
        raise HTTPException(status_code=401, detail="Unauthorized.")

    if not mongo_ready:
        roadmaps = [r for r in _mem_roadmaps if r.get("user_id") == user_id]
        roadmaps.sort(key=lambda x: x.get("created_at", datetime.fromtimestamp(0, tz=timezone.utc)), reverse=True)
        metadata = [
            {
                "roadmap_id": r.get("roadmap_id"),
                "created_at": r.get("created_at"),
                "summary": r.get("summary", {}),
            }
            for r in roadmaps[:50]
        ]
        return {"roadmaps": metadata}

    roadmaps_col = _get_collection("roadmaps")
    cursor = (
        roadmaps_col.find(
            {"user_id": user_id},
            {"_id": 0, "roadmap_id": 1, "created_at": 1, "summary": 1},
        )
        .sort("created_at", -1)
        .limit(50)
    )
    roadmaps = await cursor.to_list(length=50)
    return {"roadmaps": roadmaps}


@app.get("/roadmap/{roadmap_id}")
async def get_roadmap(
    roadmap_id: str,
    current_user: dict[str, Any] = Depends(get_current_user),
) -> dict[str, Any]:
    user_id = str(current_user.get("user_id", ""))
    if not user_id:
        raise HTTPException(status_code=401, detail="Unauthorized.")

    if not mongo_ready:
        for r in _mem_roadmaps:
            if r.get("roadmap_id") == roadmap_id and r.get("user_id") == user_id:
                return {"roadmap": r}
        raise HTTPException(status_code=404, detail="Roadmap not found.")

    roadmaps_col = _get_collection("roadmaps")
    roadmap = await roadmaps_col.find_one({"roadmap_id": roadmap_id, "user_id": user_id}, {"_id": 0})
    if not roadmap:
        raise HTTPException(status_code=404, detail="Roadmap not found.")
    return {"roadmap": roadmap}


@app.delete("/roadmap/{roadmap_id}")
async def delete_roadmap(
    roadmap_id: str,
    current_user: dict[str, Any] = Depends(get_current_user),
) -> dict[str, Any]:
    user_id = str(current_user.get("user_id", ""))
    if not user_id:
        raise HTTPException(status_code=401, detail="Unauthorized.")

    if not mongo_ready:
        before = len(_mem_roadmaps)
        _mem_roadmaps[:] = [r for r in _mem_roadmaps if not (r.get("roadmap_id") == roadmap_id and r.get("user_id") == user_id)]
        deleted = before - len(_mem_roadmaps)
        return {"deleted": deleted > 0}

    roadmaps_col = _get_collection("roadmaps")
    res = await roadmaps_col.delete_one({"roadmap_id": roadmap_id, "user_id": user_id})
    return {"deleted": res.deleted_count > 0}


class GenerateMCQRequest(BaseModel):
    skill: str


class SubmitMCQRequest(BaseModel):
    assessment_id: str
    answers: list[int]


def _norm_skill(s: str) -> str:
    return (s or "").strip().lower()


def _clamp_mcq_answers(answers: list[int], num_questions: int) -> list[int]:
    out: list[int] = []
    for i in range(num_questions):
        if i >= len(answers):
            out.append(-1)
            continue
        try:
            v = int(answers[i])
        except Exception:
            v = -1
        out.append(v if v in [0, 1, 2, 3] else -1)
    return out


def _update_roadmap_for_mcq_result(
    roadmap: dict[str, Any],
    *,
    skill: str,
    passed: bool,
) -> dict[str, Any]:
    gap_analysis = roadmap.get("gap_analysis") or {"missing": [], "partial": [], "present": []}
    missing = list(gap_analysis.get("missing") or [])
    partial = list(gap_analysis.get("partial") or [])
    present = list(gap_analysis.get("present") or [])

    target = _norm_skill(skill)

    # Reuse required_level/category from an existing item if available.
    existing = None
    for item in missing + partial + present:
        if _norm_skill(item.get("skill")) == target:
            existing = item
            break

    category = (existing or {}).get("category") or "domain"
    required_level = float((existing or {}).get("required_level", 1.0) or 1.0)

    def keep_not(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
        return [it for it in items if _norm_skill(it.get("skill")) != target]

    missing = keep_not(missing)
    partial = keep_not(partial)
    present = keep_not(present)

    if passed:
        present.append(
            {
                "skill": skill,
                "required_level": required_level,
                "current_level": required_level,
                "gap_score": 0.0,
                "category": category,
            }
        )
    else:
        missing.append(
            {
                "skill": skill,
                "required_level": 1.0,
                "current_level": 0.0,
                "gap_score": 1.0,
                "category": category,
            }
        )

    gap_analysis = {"missing": missing, "partial": partial, "present": present}

    resume_skills = roadmap.get("resume_skills") or []
    known_skills = [s.get("name") for s in resume_skills if isinstance(s, dict) and s.get("name")]
    # Treat already-present skills as known to avoid re-scheduling them.
    present_skills = [x.get("skill") for x in gap_analysis.get("present", []) if isinstance(x, dict) and x.get("skill")]
    known_skills = [str(x) for x in known_skills if x is not None]
    known_skills.extend([str(x) for x in present_skills if x is not None])
    # Dedupe case-insensitively while preserving order.
    seen_norm: set[str] = set()
    deduped: list[str] = []
    for s in known_skills:
        norm = _norm_skill(s)
        if not norm or norm in seen_norm:
            continue
        seen_norm.add(norm)
        deduped.append(s)
    known_skills = deduped

    learning_pathway = generate_learning_path(gap_analysis=gap_analysis, known_skills=known_skills)

    required_skills = [
        x.get("skill")
        for x in (gap_analysis.get("missing", []) + gap_analysis.get("partial", []))
        if isinstance(x, dict) and x.get("skill")
    ]

    skills_present_count = len(gap_analysis.get("present", []))
    total_weeks = max((item.get("week", 0) for item in learning_pathway), default=0)

    roadmap_updated = {**roadmap}
    roadmap_updated["gap_analysis"] = gap_analysis
    roadmap_updated["learning_pathway"] = learning_pathway
    roadmap_updated["required_skills"] = required_skills
    roadmap_updated["summary"] = {
        "total_weeks": total_weeks,
        "skills_to_learn": len(learning_pathway),
        "skills_present": skills_present_count,
    }
    return roadmap_updated


def _get_latest_roadmap_in_memory(user_id: str) -> dict[str, Any] | None:
    candidates = [r for r in _mem_roadmaps if r.get("user_id") == user_id]
    if not candidates:
        return None
    candidates.sort(
        key=lambda r: r.get("created_at", datetime.fromtimestamp(0, tz=timezone.utc)),
        reverse=True,
    )
    return candidates[0]


@app.post("/generate-mcq")
async def generate_mcq(
    payload: GenerateMCQRequest,
    current_user: dict[str, Any] = Depends(get_current_user),
) -> dict[str, Any]:
    user_id = str(current_user.get("user_id", ""))
    if not user_id:
        raise HTTPException(status_code=401, detail="Unauthorized.")

    skill = (payload.skill or "").strip()
    if not skill:
        raise HTTPException(status_code=400, detail="skill is required.")

    num_questions = 20
    assessment_id = str(uuid.uuid4())
    now = datetime.now(timezone.utc)
    expires_at = now + timedelta(minutes=MCQ_DURATION_MINUTES)

    gen = generate_mcqs(skill=skill, num_questions=num_questions)
    questions_public = gen["questions_public"]
    correct_answers = gen["correct_answers"]

    session_doc: dict[str, Any] = {
        "assessment_type": "mcq",
        "assessment_id": assessment_id,
        "user_id": user_id,
        "skill": skill,
        "created_at": now,
        "expires_at": expires_at,
        "mcq_status": "pending",
        "mcq_score": None,
        "coding_status": "pending",
        "final_status": "pending",
        "questions": questions_public,
        "correct_answers": correct_answers,  # internal only
    }

    if not mongo_ready:
        _mem_mcq_sessions[assessment_id] = session_doc
    else:
        assessments_col = _get_collection("assessments")
        await assessments_col.insert_one(session_doc)

    return {
        "assessment_id": assessment_id,
        "skill": skill,
        "duration_minutes": MCQ_DURATION_MINUTES,
        "expires_at": expires_at.isoformat(),
        "questions": questions_public,
        "total_questions": len(questions_public),
    }


@app.post("/submit-mcq")
async def submit_mcq(
    payload: SubmitMCQRequest,
    current_user: dict[str, Any] = Depends(get_current_user),
) -> dict[str, Any]:
    user_id = str(current_user.get("user_id", ""))
    if not user_id:
        raise HTTPException(status_code=401, detail="Unauthorized.")

    assessment_id = (payload.assessment_id or "").strip()
    if not assessment_id:
        raise HTTPException(status_code=400, detail="assessment_id is required.")

    num_questions = 20
    answers = _clamp_mcq_answers(payload.answers or [], num_questions)

    # Load session
    if not mongo_ready:
        session = _mem_mcq_sessions.get(assessment_id)
        if not session or str(session.get("user_id")) != user_id or session.get("assessment_type") != "mcq":
            raise HTTPException(status_code=404, detail="MCQ session not found.")
    else:
        assessments_col = _get_collection("assessments")
        session = await assessments_col.find_one(
            {"assessment_id": assessment_id, "user_id": user_id, "assessment_type": "mcq"}
        )
        if not session:
            raise HTTPException(status_code=404, detail="MCQ session not found.")

    expires_at = session.get("expires_at")
    if expires_at and isinstance(expires_at, str):
        expires_at = datetime.fromisoformat(expires_at)

    now = datetime.now(timezone.utc)
    if expires_at and isinstance(expires_at, datetime) and expires_at.tzinfo is None:
        expires_at = expires_at.replace(tzinfo=timezone.utc)
    timed_out = bool(expires_at and isinstance(expires_at, datetime) and now > expires_at)

    correct_answers = session.get("correct_answers") or []
    score = 0
    for i in range(num_questions):
        if i < len(correct_answers) and answers[i] == correct_answers[i]:
            score += 1

    passed_threshold = int(MCQ_PASS_THRESHOLD * num_questions)
    passed = (score >= passed_threshold) and not timed_out
    mcq_status = "passed" if passed else "failed"

    skill = str(session.get("skill") or "")
    # Interim badge only: MCQ passed unlocks coding/written.
    badge_name = f"{skill} MCQ Certified"
    badge_created = False

    # Persist session result
    if not mongo_ready:
        session["mcq_status"] = mcq_status
        session["mcq_score"] = score
        session["final_status"] = mcq_status
        session["coding_status"] = "pending"
        _mem_mcq_sessions[assessment_id] = session
    else:
        await assessments_col.update_one(
            {"assessment_id": assessment_id, "user_id": user_id, "assessment_type": "mcq"},
            {
                "$set": {
                    "mcq_status": mcq_status,
                    "mcq_score": score,
                    "final_status": mcq_status,
                    "coding_status": "pending",
                }
            },
        )

    # Create interim badge on pass (final completion happens after manager-approved coding/written).
    if passed:
        badge_doc = {
            "user_id": user_id,
            "skill": skill,
            "badge": badge_name,
            "status": "passed",
            "created_at": now,
        }

        if not mongo_ready:
            _mem_badges[:] = [
                b
                for b in _mem_badges
                if not (b.get("user_id") == user_id and _norm_skill(b.get("skill")) == _norm_skill(skill) and b.get("badge") == badge_name)
            ]
            _mem_badges.append(badge_doc)
        else:
            badges_col = _get_collection("badges")
            await badges_col.update_one(
                {"user_id": user_id, "skill": skill, "badge": badge_name},
                {"$set": badge_doc},
                upsert=True,
            )
        badge_created = True

    # Adaptive roadmap update:
    # - On MCQ fail: keep the skill in the learning path (skills_to_learn).
    # - On MCQ pass: do NOT mark skill as completed yet; manager-approved coding/written will.
    if not passed:
        if not mongo_ready:
            latest = _get_latest_roadmap_in_memory(user_id)
            if latest:
                updated = _update_roadmap_for_mcq_result(latest, skill=skill, passed=False)
                for i, r in enumerate(_mem_roadmaps):
                    if r.get("roadmap_id") == updated.get("roadmap_id") and r.get("user_id") == user_id:
                        _mem_roadmaps[i] = updated
                        break
        else:
            roadmaps_col = _get_collection("roadmaps")
            latest = await roadmaps_col.find_one({"user_id": user_id}, sort=[("created_at", -1)])
            if latest:
                updated = _update_roadmap_for_mcq_result(latest, skill=skill, passed=False)
                await roadmaps_col.update_one(
                    {"roadmap_id": updated.get("roadmap_id"), "user_id": user_id},
                    {"$set": updated},
                )

    return {
        "assessment_id": assessment_id,
        "skill": skill,
        "mcq_score": score,
        "total_questions": num_questions,
        "mcq_status": mcq_status,
        "passed": passed,
        "badge": badge_name if badge_created else None,
    }


class GenerateCodingTestRequest(BaseModel):
    skill: str


class SubmitCodeRequest(BaseModel):
    assessment_id: str
    question_id: str
    code: str


class FinalSubmitRequest(BaseModel):
    assessment_id: str


class ChatbotRequest(BaseModel):
    user_query: str
    roadmap_id: str | None = None


def _safe_skill_for_storage(skill: str) -> str:
    return (skill or "").strip()


def _validate_code_max_lines(code: str) -> None:
    lines = (code or "").splitlines()
    if len(lines) > MAX_CODE_LINES:
        raise HTTPException(status_code=400, detail=f"Max {MAX_CODE_LINES} lines allowed.")


def _get_user_display_name(current_user: dict[str, Any]) -> str:
    name = current_user.get("name")
    if isinstance(name, str) and name.strip():
        return name.strip()
    email = current_user.get("email")
    if isinstance(email, str) and email.strip():
        return email.strip().split("@")[0]
    return "User"


def _answers_to_email_map(answers: list[dict[str, Any]]) -> dict[str, str]:
    out: dict[str, str] = {}
    for a in answers or []:
        if not isinstance(a, dict):
            continue
        qid = a.get("question_id")
        code = a.get("code")
        if isinstance(qid, str) and isinstance(code, str):
            out[qid] = code
    return out


def _build_review_links(assessment_id: str) -> dict[str, str]:
    return {
        "approve": f"{APP_PUBLIC_BASE_URL}/review?status=pass&id={assessment_id}",
        "reject": f"{APP_PUBLIC_BASE_URL}/review?status=fail&id={assessment_id}",
    }


def _try_send_email(to_email: str, subject: str, body: str) -> tuple[bool, str]:
    """
    Best-effort SMTP email sender.
    If SMTP env vars are missing, returns (False, preview).
    """
    smtp_host = os.getenv("SMTP_HOST", "")
    smtp_port = int(os.getenv("SMTP_PORT", "587"))
    smtp_user = os.getenv("SMTP_USER", "")
    smtp_pass = os.getenv("SMTP_PASS", "")
    use_tls = os.getenv("SMTP_USE_TLS", "true").lower() == "true"

    if not smtp_host or not smtp_user or not smtp_pass:
        preview = f"[Email preview]\nTo: {to_email}\nSubject: {subject}\n\n{body}"
        return False, preview

    msg = EmailMessage()
    msg["To"] = to_email
    msg["Subject"] = subject
    msg.set_content(body)

    try:
        with smtplib.SMTP(smtp_host, smtp_port, timeout=20) as server:
            if use_tls:
                server.starttls()
            server.login(smtp_user, smtp_pass)
            server.send_message(msg)
        return True, "Sent via SMTP."
    except Exception as e:
        preview = f"[Email send failed: {e}]\n\n{body}"
        return False, preview


def _build_manager_email_body(
    *,
    user_name: str,
    user_email: str,
    skill: str,
    questions: list[dict[str, Any]],
    answers: list[dict[str, Any]],
    assessment_id: str,
) -> str:
    links = _build_review_links(assessment_id)
    ans_map = _answers_to_email_map(answers)

    lines: list[str] = []
    lines.append(f"User: {user_name} ({user_email})")
    lines.append(f"Skill: {skill}")
    lines.append("")

    for i, q in enumerate(questions or [], start=1):
        qid = q.get("question_id")
        prompt = q.get("prompt") or ""
        code = ans_map.get(qid, "")
        lines.append(f"Q{i}:")
        lines.append(str(prompt).strip())
        lines.append("")
        lines.append("---- Submitted Answer ----")
        lines.append(str(code).strip() or "(no answer submitted)")
        lines.append("")

    lines.append("Manager Review Links:")
    lines.append(f"Approve: {links['approve']}")
    lines.append(f"Reject: {links['reject']}")
    return "\n".join(lines).strip()


async def _has_passed_mcq_for_skill(user_id: str, skill: str) -> bool:
    """
    Best-effort check to ensure skill completion only happens when:
      - MCQ passed (Phase 1)
      - Manager approves coding/written (Phase 5)
    """
    s_norm = _norm_skill(skill)
    if not mongo_ready:
        for sess in _mem_mcq_sessions.values():
            if str(sess.get("user_id")) != str(user_id):
                continue
            if _norm_skill(sess.get("skill")) != s_norm:
                continue
            if sess.get("mcq_status") == "passed":
                return True
        return False

    import re

    assessments_col = _get_collection("assessments")
    # Case-insensitive match on skill name to tolerate naming/capitalization differences.
    skill_escaped = re.escape(skill or "")
    latest = await assessments_col.find_one(
        {
            "user_id": user_id,
            "assessment_type": "mcq",
            "skill": {"$regex": f"^{skill_escaped}$", "$options": "i"},
        },
        sort=[("created_at", -1)],
    )
    return bool(latest and latest.get("mcq_status") == "passed")


async def _get_latest_mcq_session_for_skill(user_id: str, skill: str) -> dict[str, Any] | None:
    """
    Best-effort: fetch latest MCQ session for a user + skill.
    Used for scoring (MCQ percentage) even if manager approval hasn't happened yet.
    """
    s_norm = _norm_skill(skill)
    if not mongo_ready:
        candidates: list[dict[str, Any]] = []
        for sess in _mem_mcq_sessions.values():
            if str(sess.get("user_id")) != str(user_id):
                continue
            if _norm_skill(str(sess.get("skill"))) != s_norm:
                continue
            candidates.append(sess)
        if not candidates:
            return None
        candidates.sort(key=lambda x: x.get("created_at", datetime.fromtimestamp(0, tz=timezone.utc)), reverse=True)
        return candidates[0]

    # Mongo path: case-insensitive match
    import re

    assessments_col = _get_collection("assessments")
    skill_escaped = re.escape(skill or "")
    latest = await assessments_col.find_one(
        {
            "user_id": user_id,
            "assessment_type": "mcq",
            "skill": {"$regex": f"^{skill_escaped}$", "$options": "i"},
        },
        sort=[("created_at", -1)],
    )
    return latest


def _clamp01(x: float) -> float:
    if x < 0:
        return 0.0
    if x > 1:
        return 1.0
    return x


def _compute_softskill_written_score(skill: str, answers: list[dict[str, Any]]) -> tuple[float, list[str]]:
    """
    Heuristic scoring for written email/memo answers.
    Returns: (score_0_1, reasoning_lines)
    """
    skill_norm = _norm_skill(skill)
    lower_indicators = [
        ("subject", "subject"),
        ("greeting", "dear"),
        ("greeting2", "hi"),
        ("greeting3", "hello"),
        ("closing", "sincerely"),
        ("closing2", "regards"),
        ("closing3", "thanks"),
    ]

    details: list[str] = []

    per_q_scores: list[float] = []
    for idx, a in enumerate(answers or [], start=1):
        code = a.get("code") if isinstance(a, dict) else None
        txt = (code or "").strip()
        if not txt:
            per_q_scores.append(0.0)
            details.append(f"Q{idx}: empty response.")
            continue

        t = txt.lower()
        subjectOk = "subject" in t
        greetingOk = ("dear" in t) or ("hi" in t) or ("hello" in t)
        closingOk = ("sincerely" in t) or ("regards" in t) or ("thanks" in t)
        lengthOk = len(txt) >= 80

        indicator = (1.0 if subjectOk else 0.0) + (1.0 if greetingOk else 0.0) + (1.0 if closingOk else 0.0)
        indicatorScore = indicator / 3.0
        lengthScore = _clamp01(len(txt) / 500.0)

        per = 0.6 * indicatorScore + 0.4 * lengthScore
        per_q_scores.append(per)

        bits: list[str] = []
        if subjectOk:
            bits.append("subject")
        if greetingOk:
            bits.append("greeting")
        if closingOk:
            bits.append("closing")
        if lengthOk:
            bits.append("length")
        details.append(f"Q{idx}: {', '.join(bits) if bits else 'needs structure'}.")

    if not per_q_scores:
        return 0.0, ["No written responses found."]

    avg = sum(per_q_scores) / len(per_q_scores)
    details.insert(0, f"Written scoring (soft-skill) for '{skill_norm}'.")
    return avg, details[:6]


def _compute_tech_written_score(skill: str, answers: list[dict[str, Any]]) -> tuple[float, list[str]]:
    """
    Heuristic scoring for code answers.
    Returns: (score_0_1, reasoning_lines)
    """
    skill_norm = _norm_skill(skill)
    per_q_scores: list[float] = []
    details: list[str] = []

    for idx, a in enumerate(answers or [], start=1):
        code = a.get("code") if isinstance(a, dict) else None
        txt = (code or "").strip()
        if not txt:
            per_q_scores.append(0.0)
            details.append(f"Q{idx}: empty code.")
            continue

        t = txt.lower()
        lines = txt.splitlines()
        lineCount = len(lines)

        # Basic structure indicators.
        structureHints = 0
        if "{" in txt and "}" in txt:
            structureHints += 1
        if ";" in txt:
            structureHints += 1
        if "class" in t or "public" in t:
            structureHints += 1

        # Java usually has braces and semicolons; for other tech skills it's still OK.
        if "excel" in skill_norm:
            # For Excel prompts, expect formulas/equations (heuristic).
            structureHints = 0
            if "=" in txt:
                structureHints += 1
            if "sum" in t or "avg" in t or "if(" in t:
                structureHints += 1
            if "table" in t or "column" in t:
                structureHints += 1

        indicatorScore = _clamp01(structureHints / 3.0)
        lengthScore = _clamp01(len(txt) / 1500.0)
        linesScore = _clamp01(lineCount / 120.0)

        per = 0.5 * indicatorScore + 0.3 * lengthScore + 0.2 * linesScore
        per_q_scores.append(per)
        details.append(f"Q{idx}: structure={structureHints}/3, lines={lineCount}.")

    if not per_q_scores:
        return 0.0, ["No code responses found."]

    avg = sum(per_q_scores) / len(per_q_scores)
    details.insert(0, f"Written/code scoring (technical) for '{skill_norm}'.")
    return avg, details[:6]


@app.get("/score/{assessment_id}")
async def score_assessment(
    assessment_id: str,
    current_user: dict[str, Any] = Depends(get_current_user),
) -> dict[str, Any]:
    """
    Evaluate the already-submitted coding/written assessment and the latest MCQ (same skill).
    """
    user_id = str(current_user.get("user_id", ""))
    if not user_id:
        raise HTTPException(status_code=401, detail="Unauthorized.")

    assessment_id = (assessment_id or "").strip()
    if not assessment_id:
        raise HTTPException(status_code=400, detail="assessment_id is required.")

    # Load coding session
    if not mongo_ready:
        session = _mem_coding_sessions.get(assessment_id)
        if not session or str(session.get("user_id")) != user_id:
            raise HTTPException(status_code=404, detail="Coding assessment not found.")
    else:
        coding_col = _get_collection("coding_assessments")
        session = await coding_col.find_one({"assessment_id": assessment_id, "user_id": user_id})
        if not session:
            raise HTTPException(status_code=404, detail="Coding assessment not found.")

    skill = str(session.get("skill") or "")
    answers = session.get("answers") or []
    submitted = bool(session.get("submitted", False))

    # Fetch latest MCQ session for same skill (or use explicit mcq_assessment_id if present).
    mcq_score_pct = 0.0
    mcq_score_lines: list[str] = []

    mcq_assessment_id = session.get("mcq_assessment_id")
    mcq_sess: dict[str, Any] | None = None
    if mcq_assessment_id:
        if not mongo_ready:
            mcq_sess = _mem_mcq_sessions.get(str(mcq_assessment_id))
        else:
            assessments_col = _get_collection("assessments")
            mcq_sess = await assessments_col.find_one(
                {"assessment_id": str(mcq_assessment_id), "user_id": user_id, "assessment_type": "mcq"}
            )
    if not mcq_sess:
        mcq_sess = await _get_latest_mcq_session_for_skill(user_id=user_id, skill=skill)

    if mcq_sess:
        mcq_sc = mcq_sess.get("mcq_score")
        try:
            mcq_sc = int(mcq_sc)
        except Exception:
            mcq_sc = None
        if mcq_sc is not None:
            mcq_score_pct = (mcq_sc / 20.0) * 100.0
            mcq_score_lines.append(f"MCQ score: {mcq_sc}/20.")
    else:
        mcq_score_lines.append("MCQ session not found for this skill.")

    # Compute written/code score (heuristic).
    soft_kw = ["communication", "stakeholder", "negotiation"]
    is_soft = any(k in _norm_skill(skill) for k in soft_kw)
    if is_soft:
        written_0_1, written_details = _compute_softskill_written_score(skill=skill, answers=answers)
    else:
        written_0_1, written_details = _compute_tech_written_score(skill=skill, answers=answers)

    written_score_pct = written_0_1 * 100.0

    # If test is not submitted yet, down-rank written score slightly.
    if not submitted:
        written_score_pct *= 0.5
        written_details.append("Test not marked as final-submitted yet (penalty applied).")

    final_score_pct = (0.4 * mcq_score_pct) + (0.6 * written_score_pct)

    if final_score_pct >= 80:
        approval = "High"
    elif final_score_pct >= 60:
        approval = "Medium"
    else:
        approval = "Low"

    reasoning = [
        *mcq_score_lines,
        f"Written/code score: {written_score_pct:.1f}/100.",
        f"Final weighted score: {final_score_pct:.1f}/100.",
        f"Approval chance: {approval}.",
        *written_details[:4],
    ]

    return {
        "assessment_id": assessment_id,
        "skill": skill,
        "mcq_score_percentage": round(mcq_score_pct, 1),
        "written_score_percentage": round(written_score_pct, 1),
        "final_score_percentage": round(final_score_pct, 1),
        "approval_chance": approval,
        "reasoning": reasoning,
    }


def _get_latest_coding_session_in_memory(user_id: str, skill: str) -> dict[str, Any] | None:
    candidates = [
        s
        for s in _mem_coding_sessions.values()
        if s.get("user_id") == user_id and s.get("skill") == skill and not s.get("submitted", False)
    ]
    if not candidates:
        return None
    candidates.sort(key=lambda s: s.get("start_time", datetime.fromtimestamp(0, tz=timezone.utc)), reverse=True)
    return candidates[0]


@app.post("/generate-coding-test")
async def generate_coding_test(
    payload: GenerateCodingTestRequest,
    current_user: dict[str, Any] = Depends(get_current_user),
) -> dict[str, Any]:
    user_id = str(current_user.get("user_id", ""))
    if not user_id:
        raise HTTPException(status_code=401, detail="Unauthorized.")

    skill = _safe_skill_for_storage(payload.skill)
    if not skill:
        raise HTTPException(status_code=400, detail="skill is required.")

    now = datetime.now(timezone.utc)
    if not mongo_ready:
        mcq_latest = await _get_latest_mcq_session_for_skill(user_id=user_id, skill=skill)
        mcq_assessment_id = mcq_latest.get("assessment_id") if mcq_latest else None
        existing = _get_latest_coding_session_in_memory(user_id=user_id, skill=skill)
        if existing:
            expires_at = existing.get("expires_at")
            if isinstance(expires_at, datetime) and now <= expires_at:
                answered_ids = [a.get("question_id") for a in existing.get("answers") or [] if isinstance(a, dict)]
                answered_set = {str(x) for x in answered_ids if x}
                current_index = 0
                for idx, q in enumerate(existing.get("questions") or []):
                    qid = q.get("question_id")
                    if qid and str(qid) not in answered_set:
                        current_index = idx
                        break
                    current_index = idx + 1
                return {
                    "assessment_id": existing["assessment_id"],
                    "skill": existing["skill"],
                    "duration_minutes": CODING_DURATION_MINUTES,
                    "start_time": existing.get("start_time"),
                    "expires_at": existing.get("expires_at").isoformat() if isinstance(existing.get("expires_at"), datetime) else None,
                    "questions": existing.get("questions"),
                    "current_question_index": current_index,
                    "submitted": existing.get("submitted", False),
                    "manager_status": existing.get("manager_status", "pending"),
                    "answered_question_ids": list(answered_set),
                    "answers": existing.get("answers") or [],
                }

        # Expired or none: generate new test
        gen = generate_coding_questions(skill=skill)
        questions = []
        for i, q in enumerate(gen.get("questions") or [], start=1):
            questions.append(
                {
                    "question_id": str(q.get("question_id") or uuid.uuid4()),
                    "difficulty": q.get("difficulty"),
                    "prompt": q.get("prompt"),
                }
            )

        assessment_id = str(uuid.uuid4())
        start_time = now
        expires_at = now + timedelta(minutes=CODING_DURATION_MINUTES)
        doc = {
            "assessment_type": "coding",
            "assessment_id": assessment_id,
            "user_id": user_id,
            "skill": skill,
            "questions": questions,
            "answers": [],
            "status": "pending",
            "start_time": start_time,
            "expires_at": expires_at,
            "submitted": False,
            "submitted_at": None,
            "manager_status": "pending",
            "mcq_assessment_id": mcq_assessment_id,
        }
        _mem_coding_sessions[assessment_id] = doc
        return {
            "assessment_id": assessment_id,
            "skill": skill,
            "duration_minutes": CODING_DURATION_MINUTES,
            "start_time": start_time.isoformat(),
            "expires_at": expires_at.isoformat(),
            "questions": questions,
            "current_question_index": 0,
            "submitted": False,
            "manager_status": "pending",
            "answered_question_ids": [],
            "answers": [],
            "mcq_assessment_id": mcq_assessment_id,
        }

    # Mongo mode
    mcq_latest = await _get_latest_mcq_session_for_skill(user_id=user_id, skill=skill)
    mcq_assessment_id = mcq_latest.get("assessment_id") if mcq_latest else None

    coding_col = _get_collection("coding_assessments")
    existing = await coding_col.find_one(
        {"user_id": user_id, "skill": skill, "submitted": False},
        sort=[("start_time", -1)],
    )
    if existing:
        expires_at = existing.get("expires_at")
        if isinstance(expires_at, datetime) and now <= expires_at:
            answered = existing.get("answers") or []
            answered_set = {str(a.get("question_id")) for a in answered if isinstance(a, dict) and a.get("question_id")}
            current_index = 0
            for idx, q in enumerate(existing.get("questions") or []):
                qid = q.get("question_id")
                if qid and str(qid) not in answered_set:
                    current_index = idx
                    break
                current_index = idx + 1
            return {
                "assessment_id": existing["assessment_id"],
                "skill": existing["skill"],
                "duration_minutes": CODING_DURATION_MINUTES,
                "start_time": existing.get("start_time"),
                "expires_at": expires_at.isoformat() if isinstance(expires_at, datetime) else None,
                "questions": existing.get("questions"),
                "current_question_index": current_index,
                "submitted": existing.get("submitted", False),
                "manager_status": existing.get("manager_status", "pending"),
                "answered_question_ids": list(answered_set),
                "answers": existing.get("answers") or [],
                "mcq_assessment_id": existing.get("mcq_assessment_id") or mcq_assessment_id,
            }

    # Generate new in mongo
    gen = generate_coding_questions(skill=skill)
    questions = []
    for q in gen.get("questions") or []:
        questions.append(
            {
                "question_id": str(q.get("question_id") or uuid.uuid4()),
                "difficulty": q.get("difficulty"),
                "prompt": q.get("prompt"),
            }
        )

    assessment_id = str(uuid.uuid4())
    start_time = now
    expires_at = now + timedelta(minutes=CODING_DURATION_MINUTES)
    doc = {
        "assessment_type": "coding",
        "assessment_id": assessment_id,
        "user_id": user_id,
        "skill": skill,
        "questions": questions,
        "answers": [],
        "status": "pending",
        "start_time": start_time,
        "expires_at": expires_at,
        "submitted": False,
        "submitted_at": None,
        "manager_status": "pending",
        "mcq_assessment_id": mcq_assessment_id,
    }
    await coding_col.insert_one(doc)
    return {
        "assessment_id": assessment_id,
        "skill": skill,
        "duration_minutes": CODING_DURATION_MINUTES,
        "start_time": start_time.isoformat(),
        "expires_at": expires_at.isoformat(),
        "questions": questions,
        "current_question_index": 0,
        "submitted": False,
        "manager_status": "pending",
        "answered_question_ids": [],
        "answers": [],
        "mcq_assessment_id": mcq_assessment_id,
    }


@app.post("/submit-code")
async def submit_code(
    payload: SubmitCodeRequest,
    current_user: dict[str, Any] = Depends(get_current_user),
) -> dict[str, Any]:
    user_id = str(current_user.get("user_id", ""))
    if not user_id:
        raise HTTPException(status_code=401, detail="Unauthorized.")

    assessment_id = (payload.assessment_id or "").strip()
    question_id = (payload.question_id or "").strip()
    code = payload.code or ""
    if not assessment_id or not question_id:
        raise HTTPException(status_code=400, detail="assessment_id and question_id are required.")

    _validate_code_max_lines(code)

    now = datetime.now(timezone.utc)

    if not mongo_ready:
        session = _mem_coding_sessions.get(assessment_id)
        if not session or session.get("user_id") != user_id:
            raise HTTPException(status_code=404, detail="Coding test session not found.")
        expires_at = session.get("expires_at")
        if isinstance(expires_at, datetime) and now > expires_at:
            raise HTTPException(status_code=400, detail="Test time expired. Please generate a new coding test.")
        if session.get("submitted", False):
            raise HTTPException(status_code=409, detail="Coding test already submitted.")

        # Validate question belongs to test.
        questions = session.get("questions") or []
        if not any(q.get("question_id") == question_id for q in questions if isinstance(q, dict)):
            raise HTTPException(status_code=400, detail="Invalid question_id for this test.")

        answers = session.get("answers") or []
        answers = [a for a in answers if not (isinstance(a, dict) and a.get("question_id") == question_id)]
        answers.append({"question_id": question_id, "code": code})
        session["answers"] = answers
        _mem_coding_sessions[assessment_id] = session

        answered_set = {str(a.get("question_id")) for a in answers if isinstance(a, dict) and a.get("question_id")}
        current_index = 0
        for idx, q in enumerate(questions):
            qid = q.get("question_id")
            if qid and str(qid) not in answered_set:
                current_index = idx
                break
            current_index = idx + 1

        return {
            "assessment_id": assessment_id,
            "saved": True,
            "answered_question_ids": list(answered_set),
            "current_question_index": current_index if current_index <= 2 else 2,
            "submitted": False,
        }

    coding_col = _get_collection("coding_assessments")
    session = await coding_col.find_one({"assessment_id": assessment_id, "user_id": user_id})
    if not session:
        raise HTTPException(status_code=404, detail="Coding test session not found.")
    expires_at = session.get("expires_at")
    if isinstance(expires_at, datetime) and now > expires_at:
        raise HTTPException(status_code=400, detail="Test time expired. Please generate a new coding test.")
    if session.get("submitted", False):
        raise HTTPException(status_code=409, detail="Coding test already submitted.")

    questions = session.get("questions") or []
    if not any(q.get("question_id") == question_id for q in questions if isinstance(q, dict)):
        raise HTTPException(status_code=400, detail="Invalid question_id for this test.")

    answers = session.get("answers") or []
    answers = [a for a in answers if not (isinstance(a, dict) and a.get("question_id") == question_id)]
    answers.append({"question_id": question_id, "code": code})

    await coding_col.update_one(
        {"assessment_id": assessment_id, "user_id": user_id},
        {"$set": {"answers": answers}},
    )

    answered_set = {str(a.get("question_id")) for a in answers if isinstance(a, dict) and a.get("question_id")}
    current_index = 0
    for idx, q in enumerate(questions):
        qid = q.get("question_id")
        if qid and str(qid) not in answered_set:
            current_index = idx
            break
        current_index = idx + 1

    return {
        "assessment_id": assessment_id,
        "saved": True,
        "answered_question_ids": list(answered_set),
        "current_question_index": current_index if current_index <= 2 else 2,
        "submitted": False,
    }


@app.post("/final-submit")
async def final_submit(
    payload: FinalSubmitRequest,
    current_user: dict[str, Any] = Depends(get_current_user),
) -> dict[str, Any]:
    user_id = str(current_user.get("user_id", ""))
    if not user_id:
        raise HTTPException(status_code=401, detail="Unauthorized.")

    assessment_id = (payload.assessment_id or "").strip()
    if not assessment_id:
        raise HTTPException(status_code=400, detail="assessment_id is required.")

    now = datetime.now(timezone.utc)
    user_name = _get_user_display_name(current_user)
    user_email = str(current_user.get("email", ""))

    def do_mark_and_email(session: dict[str, Any]) -> dict[str, Any]:
        if session.get("submitted", False):
            return {
                "assessment_id": assessment_id,
                "already_submitted": True,
                "manager_status": session.get("manager_status", "pending"),
            }

        session["submitted"] = True
        session["submitted_at"] = now
        session["status"] = "submitted"
        session["manager_status"] = "pending"
        session["final_status"] = "submitted"

        questions = session.get("questions") or []
        answers = session.get("answers") or []

        email_body = _build_manager_email_body(
            user_name=user_name,
            user_email=user_email,
            skill=session.get("skill") or "",
            questions=questions,
            answers=answers,
            assessment_id=assessment_id,
        )
        subject = f"Coding Test Submission - {session.get('skill') or ''}"
        sent, info = _try_send_email(EMAIL_TO_MANAGER, subject, email_body)
        session["email_sent"] = sent
        session["email_info"] = info

        return {
            "assessment_id": assessment_id,
            "already_submitted": False,
            "manager_status": "pending",
            "email_sent": sent,
            "email_info": info if sent is False else "Sent.",
        }

    if not mongo_ready:
        session = _mem_coding_sessions.get(assessment_id)
        if not session or session.get("user_id") != user_id:
            raise HTTPException(status_code=404, detail="Coding test session not found.")
        result = do_mark_and_email(session)
        _mem_coding_sessions[assessment_id] = session
        return result

    coding_col = _get_collection("coding_assessments")
    session = await coding_col.find_one({"assessment_id": assessment_id, "user_id": user_id})
    if not session:
        raise HTTPException(status_code=404, detail="Coding test session not found.")

    result = do_mark_and_email(session)

    # Persist updated fields
    await coding_col.update_one(
        {"assessment_id": assessment_id, "user_id": user_id},
        {
            "$set": {
                "submitted": session.get("submitted"),
                "submitted_at": session.get("submitted_at"),
                "status": session.get("status"),
                "manager_status": session.get("manager_status"),
                "final_status": session.get("final_status"),
                "email_sent": session.get("email_sent"),
                "email_info": session.get("email_info"),
            }
        },
    )

    return result


@app.get("/review")
async def review(
    assessment_id: str | None = None,
    id: str | None = None,
    status: str = "pass",
) -> dict[str, Any]:
    """
    Manager approval endpoint.

    Query params:
      - assessment_id: coding assessment id
      - status: pass|fail
    """
    assessment_id = (assessment_id or id or "").strip()
    status_norm = (status or "").strip().lower()
    if not assessment_id:
        raise HTTPException(status_code=400, detail="assessment_id is required.")
    if status_norm not in ["pass", "fail"]:
        raise HTTPException(status_code=400, detail="status must be pass or fail.")

    target_passed = status_norm == "pass"

    mcq_passed = False

    def do_review(session: dict[str, Any]) -> dict[str, Any]:
        if session.get("manager_status") in ["passed", "failed"]:
            return {
                "assessment_id": assessment_id,
                "status": session.get("manager_status"),
                "badge": session.get("badge"),
            }

        skill = str(session.get("skill") or "")

        if target_passed:
            session["manager_status"] = "passed"
            session["status"] = "passed"
            session["final_status"] = "passed"
            if mcq_passed:
                # Final completion badge only after MCQ + manager-approved coding/written.
                session["badge"] = f"{skill} Certified"
            else:
                session["badge"] = f"{skill} Coding Certified"
        else:
            session["manager_status"] = "failed"
            session["status"] = "failed"
            session["final_status"] = "failed"
            session["badge"] = None

        return {"skill": skill, "badge_created": target_passed and mcq_passed}

    # In-memory path
    if not mongo_ready:
        session = _mem_coding_sessions.get(assessment_id)
        if not session:
            raise HTTPException(status_code=404, detail="Coding assessment not found.")

        mcq_passed = await _has_passed_mcq_for_skill(str(session.get("user_id", "")), str(session.get("skill", "")))
        do_review(session)

        if target_passed and mcq_passed:
            # Create final completion badge + update roadmap to move skill to present/completed.
            final_badge_name = f"{session.get('skill')} Certified"
            user_id_s = str(session.get("user_id") or "")
            latest = _get_latest_roadmap_in_memory(user_id_s)
            if latest:
                updated = _update_roadmap_for_mcq_result(latest, skill=session.get("skill") or "", passed=True)
                for i, r in enumerate(_mem_roadmaps):
                    if r.get("roadmap_id") == updated.get("roadmap_id") and r.get("user_id") == user_id_s:
                        _mem_roadmaps[i] = updated
                        break

            badge_doc = {
                "user_id": session.get("user_id"),
                "skill": session.get("skill"),
                "badge": final_badge_name,
                "status": "passed",
                "created_at": datetime.now(timezone.utc),
            }
            _mem_badges[:] = [
                b
                for b in _mem_badges
                if not (
                    b.get("user_id") == badge_doc["user_id"]
                    and _norm_skill(b.get("skill")) == _norm_skill(badge_doc.get("skill"))
                    and b.get("badge") == final_badge_name
                )
            ]
            _mem_badges.append(badge_doc)
        else:
            if not target_passed:
                latest = _get_latest_roadmap_in_memory(str(session.get("user_id", "")))
                if latest:
                    updated = _update_roadmap_for_mcq_result(latest, skill=session.get("skill") or "", passed=False)
                    for i, r in enumerate(_mem_roadmaps):
                        if r.get("roadmap_id") == updated.get("roadmap_id") and r.get("user_id") == updated.get("user_id"):
                            _mem_roadmaps[i] = updated
                            break
        _mem_coding_sessions[assessment_id] = session
        return {"assessment_id": assessment_id, "status": session.get("manager_status"), "badge": session.get("badge")}

    # Mongo path
    coding_col = _get_collection("coding_assessments")
    session = await coding_col.find_one({"assessment_id": assessment_id})
    if not session:
        raise HTTPException(status_code=404, detail="Coding assessment not found.")

    mcq_passed = await _has_passed_mcq_for_skill(str(session.get("user_id", "")), str(session.get("skill", "")))
    review_result = do_review(session)
    if target_passed and mcq_passed:
        # Final completion: update roadmap + final badge.
        final_badge_name = f"{session.get('skill')} Certified"
        badges_col = _get_collection("badges")
        await badges_col.update_one(
            {"user_id": session.get("user_id"), "skill": session.get("skill"), "badge": final_badge_name},
            {
                "$set": {
                    "user_id": session.get("user_id"),
                    "skill": session.get("skill"),
                    "badge": final_badge_name,
                    "status": "passed",
                    "created_at": datetime.now(timezone.utc),
                }
            },
            upsert=True,
        )

        roadmaps_col = _get_collection("roadmaps")
        latest = await roadmaps_col.find_one({"user_id": session.get("user_id")}, sort=[("created_at", -1)])
        if latest:
            updated = _update_roadmap_for_mcq_result(latest, skill=session.get("skill") or "", passed=True)
            await roadmaps_col.update_one(
                {"roadmap_id": updated.get("roadmap_id"), "user_id": updated.get("user_id")},
                {"$set": updated},
            )
    elif target_passed and not mcq_passed:
        # Coding approved but MCQ not passed: create coding badge only; do not complete roadmap.
        coding_badge_name = f"{session.get('skill')} Coding Certified"
        badges_col = _get_collection("badges")
        await badges_col.update_one(
            {"user_id": session.get("user_id"), "skill": session.get("skill"), "badge": coding_badge_name},
            {
                "$set": {
                    "user_id": session.get("user_id"),
                    "skill": session.get("skill"),
                    "badge": coding_badge_name,
                    "status": "passed",
                    "created_at": datetime.now(timezone.utc),
                }
            },
            upsert=True,
        )
    else:
        # Manager rejected: add skill back to learning.
        roadmaps_col = _get_collection("roadmaps")
        latest = await roadmaps_col.find_one({"user_id": session.get("user_id")}, sort=[("created_at", -1)])
        if latest:
            updated = _update_roadmap_for_mcq_result(latest, skill=session.get("skill") or "", passed=False)
            await roadmaps_col.update_one(
                {"roadmap_id": updated.get("roadmap_id"), "user_id": updated.get("user_id")},
                {"$set": updated},
            )

    await coding_col.update_one(
        {"assessment_id": assessment_id},
        {
            "$set": {
                "manager_status": session.get("manager_status"),
                "status": session.get("status"),
                "final_status": session.get("final_status"),
                "badge": session.get("badge"),
            }
        },
    )
    return {"assessment_id": assessment_id, "status": session.get("manager_status"), "badge": session.get("badge")}


@app.get("/coding-assessment-status")
async def coding_assessment_status(
    assessment_id: str,
    current_user: dict[str, Any] = Depends(get_current_user),
) -> dict[str, Any]:
    user_id = str(current_user.get("user_id", ""))
    assessment_id = (assessment_id or "").strip()
    if not assessment_id:
        raise HTTPException(status_code=400, detail="assessment_id is required.")

    if not mongo_ready:
        session = _mem_coding_sessions.get(assessment_id)
        if not session or session.get("user_id") != user_id:
            raise HTTPException(status_code=404, detail="Coding assessment not found.")
        return {
            "assessment_id": assessment_id,
            "manager_status": session.get("manager_status", "pending"),
            "submitted": session.get("submitted", False),
            "badge": session.get("badge"),
        }

    coding_col = _get_collection("coding_assessments")
    session = await coding_col.find_one({"assessment_id": assessment_id, "user_id": user_id})
    if not session:
        raise HTTPException(status_code=404, detail="Coding assessment not found.")
    return {
        "assessment_id": assessment_id,
        "manager_status": session.get("manager_status", "pending"),
        "submitted": session.get("submitted", False),
        "badge": session.get("badge"),
    }


def _roadmap_to_chat_context(roadmap: dict[str, Any]) -> dict[str, Any]:
    """
    Build a compact, grounded context payload for chatbot prompting.
    """
    gap = roadmap.get("gap_analysis") or {}
    missing = gap.get("missing") or []
    partial = gap.get("partial") or []
    present = gap.get("present") or []
    pathway = roadmap.get("learning_pathway") or []

    missing_simple = [
        {
            "skill": x.get("skill"),
            "required_level": x.get("required_level"),
            "current_level": x.get("current_level"),
            "gap_score": x.get("gap_score"),
        }
        for x in missing[:30]
        if isinstance(x, dict)
    ]
    partial_simple = [
        {
            "skill": x.get("skill"),
            "required_level": x.get("required_level"),
            "current_level": x.get("current_level"),
            "gap_score": x.get("gap_score"),
        }
        for x in partial[:30]
        if isinstance(x, dict)
    ]
    present_simple = [x.get("skill") for x in present if isinstance(x, dict) and x.get("skill")]

    pathway_simple = [
        {
            "order": p.get("order"),
            "week": p.get("week"),
            "skill": p.get("skill"),
            "priority": p.get("priority"),
            "reason": p.get("reason"),
        }
        for p in pathway[:120]
        if isinstance(p, dict)
    ]

    resume_skills = roadmap.get("resume_skills") or []
    resume_simple = [
        {
            "name": x.get("name"),
            "level": x.get("level"),
            "category": x.get("category"),
        }
        for x in resume_skills[:80]
        if isinstance(x, dict)
    ]

    return {
        "detected_domain": roadmap.get("detected_domain", "IT"),
        "summary": roadmap.get("summary") or {},
        "resume_skills": resume_simple,
        "missing_skills": missing_simple,
        "partial_skills": partial_simple,
        "present_skills": present_simple,
        "learning_pathway": pathway_simple,
    }


def _to_datetime_or_none(value: Any) -> datetime | None:
    if isinstance(value, datetime):
        return value if value.tzinfo else value.replace(tzinfo=timezone.utc)
    if isinstance(value, str):
        s = value.strip()
        if not s:
            return None
        try:
            # Handle common "Z" suffix.
            if s.endswith("Z"):
                s = s[:-1] + "+00:00"
            dt = datetime.fromisoformat(s)
            return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)
        except Exception:
            return None
    return None


def _relative_time_text(ts: datetime, now: datetime) -> str:
    delta_s = int(max(0, (now - ts).total_seconds()))
    if delta_s < 60:
        return "just now"
    if delta_s < 3600:
        mins = delta_s // 60
        return f"{mins} minute{'s' if mins != 1 else ''} ago"
    if delta_s < 86400:
        hrs = delta_s // 3600
        return f"{hrs} hour{'s' if hrs != 1 else ''} ago"
    days = delta_s // 86400
    return f"{days} day{'s' if days != 1 else ''} ago"


def _priority_label_from_importance(score: float) -> str:
    if score >= 80:
        return "High Priority"
    if score >= 60:
        return "Medium Priority"
    return "Low Priority"


def _compute_skill_importance_from_roadmap(roadmap: dict[str, Any]) -> list[dict[str, Any]]:
    """
    Explainable skill-importance ranking (0-100) from latest roadmap data.
    Factors:
    - required_level (strongest signal)
    - gap_score (higher gap => higher urgency to prioritize learning)
    - category criticality hint (technical/core categories slightly boosted)
    """
    gap = roadmap.get("gap_analysis") or {}
    items = (gap.get("missing") or []) + (gap.get("partial") or []) + (gap.get("present") or [])

    by_skill: dict[str, dict[str, Any]] = {}
    for x in items:
        if not isinstance(x, dict):
            continue
        skill_name = str(x.get("skill", "")).strip()
        if not skill_name:
            continue
        key = _norm_skill(skill_name)
        required_level = float(x.get("required_level", 0.0) or 0.0)
        current_level = float(x.get("current_level", 0.0) or 0.0)
        gap_score = max(0.0, min(1.0, float(x.get("gap_score", max(0.0, required_level - current_level)) or 0.0)))
        category = str(x.get("category", "domain") or "domain")

        # Category criticality proxy (kept deterministic and small).
        category_boost_map = {
            "programming": 0.14,
            "database": 0.14,
            "analytics": 0.12,
            "cloud": 0.12,
            "domain": 0.10,
            "tool": 0.08,
            "soft_skill": 0.08,
        }
        category_boost = category_boost_map.get(category.strip().lower(), 0.08)

        # Weighted normalized score [0..1].
        normalized = (
            0.60 * max(0.0, min(1.0, required_level))
            + 0.30 * gap_score
            + 0.10 * category_boost
        )
        importance = int(round(max(0.0, min(1.0, normalized)) * 100))
        reason = (
            f"{skill_name} is prioritized due to required level {required_level:.2f}, "
            f"current level {current_level:.2f}, and gap {gap_score:.2f}."
        )

        existing = by_skill.get(key)
        if (not existing) or (importance > int(existing.get("importance", 0))):
            by_skill[key] = {
                "name": skill_name,
                "importance": importance,
                "priority_label": _priority_label_from_importance(float(importance)),
                "reason": reason,
                "category": category,
                "required_level": required_level,
                "current_level": current_level,
                "gap_score": gap_score,
            }

    ranked = sorted(by_skill.values(), key=lambda s: int(s.get("importance", 0)), reverse=True)

    # Top-3 badge marker for frontend convenience.
    for idx, s in enumerate(ranked):
        s["is_top3"] = idx < 3

    return ranked


@app.get("/notifications/{user_id}")
async def get_notifications(
    user_id: str,
    current_user: dict[str, Any] = Depends(get_current_user),
) -> dict[str, Any]:
    """
    Smart user-specific notifications:
    - inactivity
    - progress readiness
    - short-term achievement
    """
    token_user_id = str(current_user.get("user_id", ""))
    req_user_id = (user_id or "").strip()
    if req_user_id in ("", "me"):
        req_user_id = token_user_id
    if not token_user_id or req_user_id != token_user_id:
        raise HTTPException(status_code=403, detail="Forbidden.")

    now = datetime.now(timezone.utc)

    # 1) Load latest roadmap (for total steps).
    roadmap: dict[str, Any] | None = None
    if not mongo_ready:
        roadmap = _get_latest_roadmap_in_memory(req_user_id)
    else:
        roadmaps_col = _get_collection("roadmaps")
        roadmap = await roadmaps_col.find_one({"user_id": req_user_id}, {"_id": 0}, sort=[("created_at", -1)])

    total_steps = len((roadmap or {}).get("learning_pathway") or [])
    roadmap_created_at = _to_datetime_or_none((roadmap or {}).get("created_at"))
    roadmap_skill_names = {
        _norm_skill(str(x.get("skill")))
        for x in ((roadmap or {}).get("learning_pathway") or [])
        if isinstance(x, dict) and x.get("skill")
    }

    # 2) Derive completion + activity using badges and assessments.
    badges: list[dict[str, Any]] = []
    assessments: list[dict[str, Any]] = []
    if not mongo_ready:
        badges = [b for b in _mem_badges if b.get("user_id") == req_user_id]
        assessments = [a for a in _mem_assessments if a.get("user_id") == req_user_id]
    else:
        badges_col = _get_collection("badges")
        assessments_col = _get_collection("assessments")
        badges = await badges_col.find({"user_id": req_user_id}, {"_id": 0}).to_list(length=1000)
        assessments = await assessments_col.find({"user_id": req_user_id}, {"_id": 0}).to_list(length=1000)

    completed_skill_names: set[str] = set()
    completion_events: list[datetime] = []

    for b in badges:
        if not isinstance(b, dict):
            continue
        badge_name = str(b.get("badge", "")).lower()
        # Final completion badges: "... Certified" but not "MCQ Certified".
        if badge_name.endswith("certified") and "mcq certified" not in badge_name:
            skill_name = _norm_skill(str(b.get("skill", "")))
            if not skill_name:
                continue
            if not roadmap_skill_names or skill_name in roadmap_skill_names:
                completed_skill_names.add(skill_name)
            dt = _to_datetime_or_none(b.get("created_at"))
            if dt:
                completion_events.append(dt)

    for a in assessments:
        if not isinstance(a, dict):
            continue
        if str(a.get("assessment_type", "")) != "coding":
            continue
        if str(a.get("manager_status", "")).lower() != "passed":
            continue
        dt = _to_datetime_or_none(a.get("updated_at")) or _to_datetime_or_none(a.get("created_at"))
        if dt:
            completion_events.append(dt)

    completed_steps = len(completed_skill_names) if total_steps > 0 else 0
    completion_pct = round((completed_steps / total_steps) * 100.0, 1) if total_steps > 0 else 0.0

    last_completion_at = max(completion_events) if completion_events else None
    completed_last_24h = sum(1 for d in completion_events if (now - d).total_seconds() <= 86400)

    notifications: list[dict[str, Any]] = []
    seen_ids: set[str] = set()

    def add_note(note_id: str, message: str, level: str, ts: datetime | None) -> None:
        if note_id in seen_ids:
            return
        seen_ids.add(note_id)
        t = ts or now
        notifications.append(
            {
                "id": note_id,
                "message": message,
                "level": level,  # warning | success | info
                "timestamp": t.isoformat(),
                "relative_time": _relative_time_text(t, now),
            }
        )

    # Inactivity: no completed step in 2+ days.
    inactivity_anchor = last_completion_at or roadmap_created_at
    if inactivity_anchor and (now - inactivity_anchor).total_seconds() >= 2 * 86400:
        days = max(2, int((now - inactivity_anchor).total_seconds() // 86400))
        add_note(
            "inactivity-2d",
            f"You haven't completed any step in {days} days.",
            "warning",
            inactivity_anchor,
        )

    # Progress readiness.
    if completion_pct >= 80.0 and total_steps > 0:
        add_note(
            "progress-80",
            f"You're {int(completion_pct)}% ready for the job!",
            "success",
            last_completion_at or now,
        )

    # Achievement in short time.
    if completed_last_24h >= 2:
        add_note(
            "achievement-fast",
            f"Great progress! You completed {completed_last_24h} steps recently 🚀",
            "success",
            last_completion_at or now,
        )

    # Helpful default if no rule fired.
    if not notifications:
        add_note(
            "keep-going",
            "You're on track. Complete your next roadmap step to unlock more progress insights.",
            "info",
            now,
        )

    # Most recent first
    notifications.sort(key=lambda x: x.get("timestamp", ""), reverse=True)

    return {
        "user_id": req_user_id,
        "completion": {
            "completed_steps": completed_steps,
            "total_steps": total_steps,
            "percentage": completion_pct,
        },
        "unread_count": len(notifications),
        "notifications": notifications,
    }


@app.get("/skill-importance/{user_id}")
async def skill_importance(
    user_id: str,
    current_user: dict[str, Any] = Depends(get_current_user),
) -> dict[str, Any]:
    token_user_id = str(current_user.get("user_id", ""))
    req_user_id = (user_id or "").strip()
    if req_user_id in ("", "me"):
        req_user_id = token_user_id
    if not token_user_id or req_user_id != token_user_id:
        raise HTTPException(status_code=403, detail="Forbidden.")

    roadmap: dict[str, Any] | None = None
    if not mongo_ready:
        roadmap = _get_latest_roadmap_in_memory(req_user_id)
    else:
        roadmaps_col = _get_collection("roadmaps")
        roadmap = await roadmaps_col.find_one({"user_id": req_user_id}, {"_id": 0}, sort=[("created_at", -1)])

    if not roadmap:
        raise HTTPException(status_code=404, detail="No roadmap found. Run analysis first.")

    ranked = _compute_skill_importance_from_roadmap(roadmap)
    return {
        "user_id": req_user_id,
        "detected_domain": roadmap.get("detected_domain", "IT"),
        "skills": ranked,
    }


@app.post("/chatbot")
async def chatbot(
    payload: ChatbotRequest,
    current_user: dict[str, Any] = Depends(get_current_user),
) -> dict[str, Any]:
    """
    AI Learning Assistant chatbot endpoint.
    Grounded only on the user's roadmap data.
    """
    user_id = str(current_user.get("user_id", ""))
    if not user_id:
        raise HTTPException(status_code=401, detail="Unauthorized.")

    user_query = (payload.user_query or "").strip()
    if not user_query:
        raise HTTPException(status_code=400, detail="user_query is required.")

    # Load target roadmap (specific or latest).
    roadmap: dict[str, Any] | None = None
    roadmap_id = (payload.roadmap_id or "").strip() or None

    if not mongo_ready:
        candidates = [r for r in _mem_roadmaps if r.get("user_id") == user_id]
        if roadmap_id:
            for r in candidates:
                if r.get("roadmap_id") == roadmap_id:
                    roadmap = r
                    break
        else:
            candidates.sort(key=lambda x: x.get("created_at", datetime.fromtimestamp(0, tz=timezone.utc)), reverse=True)
            roadmap = candidates[0] if candidates else None
    else:
        roadmaps_col = _get_collection("roadmaps")
        if roadmap_id:
            roadmap = await roadmaps_col.find_one({"roadmap_id": roadmap_id, "user_id": user_id}, {"_id": 0})
        else:
            roadmap = await roadmaps_col.find_one({"user_id": user_id}, {"_id": 0}, sort=[("created_at", -1)])

    if not roadmap:
        raise HTTPException(status_code=404, detail="No roadmap found for chatbot context. Run analysis first.")

    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        raise HTTPException(status_code=503, detail="GROQ_API_KEY not configured.")

    context = _roadmap_to_chat_context(roadmap)

    system_prompt = (
        "You are an AI Learning Assistant for a skill-gap roadmap.\n"
        "Rules:\n"
        "1) Use ONLY the provided roadmap/skill context. Do not hallucinate.\n"
        "2) Always explain WHY with a reasoning trace in bullet points.\n"
        "3) If data is missing, say explicitly: 'Not found in your roadmap data.'\n"
        "4) Keep response concise, clear, and actionable.\n"
        "5) Focus only on skill gaps, roadmap order, and what to learn next.\n"
    )

    user_content = (
        f"Context JSON:\n{context}\n\n"
        f"User question:\n{user_query}\n\n"
        "Respond in plain text with this structure:\n"
        "- Direct answer\n"
        "- Reasoning Trace (3-6 bullets)\n"
        "- Next Step"
    )

    client = Groq(api_key=api_key, timeout=45)
    completion = None
    last_err: Exception | None = None
    for model_name in CHATBOT_MODEL_CANDIDATES:
        try:
            completion = client.chat.completions.create(
                model=model_name,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_content},
                ],
                temperature=0.2,
            )
            break
        except Exception as e:
            last_err = e
            continue

    if completion is None:
        raise HTTPException(status_code=503, detail=f"Chatbot model unavailable: {last_err}")

    answer = (completion.choices[0].message.content or "").strip()
    if not answer:
        raise HTTPException(status_code=503, detail="Empty chatbot response.")

    return {
        "roadmap_id": roadmap.get("roadmap_id"),
        "answer": answer,
    }


@app.get("/health")
async def health() -> dict[str, str]:
    return {"status": "ok", "model": "llama-3.3-70b-versatile"}


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
