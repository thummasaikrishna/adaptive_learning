"""
Skill extraction and skill-gap computation.

This module is responsible for:
- Extracting skills from resume / job-description text via the Groq API.
- Computing a skill gap report (missing / partial / present) between resume skills and JD skills.
"""

from __future__ import annotations

import json
import os
from typing import Any

from dotenv import load_dotenv
from groq import Groq

# Load GROQ_API_KEY from .env (if present). This is safe to call multiple times.
load_dotenv()

SYSTEM_PROMPT = (
    "You are a skill extraction engine. Extract skills from the given text and return ONLY valid JSON with no explanation, no markdown, no preamble. "
    "Format: { skills: [ {name: string, level: float 0-1, category: string} ] } "
    "Categories must be one of: programming, database, cloud, analytics, soft_skill, domain, tool. "
    "Level is 0.0 for basic/mentioned once to 1.0 for expert/mentioned many times."
)

# Preferred and fallback models for resilience against model deprecations.
MODEL_CANDIDATES = [
    "llama-3.3-70b-versatile",
    "llama-3.1-8b-instant",
]


def _safe_parse_json_object(content: str) -> dict[str, Any]:
    """
    Parse a model response that should contain ONLY JSON.

    Sometimes LLMs may include wrapping like ```json ... ```, so we defensively strip those.
    """
    cleaned = (content or "").strip()

    # Remove common code-fence wrapping if it exists.
    if cleaned.startswith("```"):
        # Example: ```json\n{...}\n```
        cleaned = cleaned.strip("`")
        # After stripping backticks, there may still be a "json" prefix on the first line.
        if "\n" in cleaned:
            first_line, rest = cleaned.split("\n", 1)
            if first_line.strip().lower() == "json":
                cleaned = rest.strip()

    return json.loads(cleaned)


def extract_skills(text: str, source: str) -> list[dict[str, Any]]:
    """
    Extract structured skills from text using the Groq API.

    Returns ONLY valid parsed JSON in the expected format:
      { "skills": [ { "name": string, "level": float 0-1, "category": string }, ... ] }

    On any failure, returns an empty list.
    """
    try:
        if not text or not text.strip():
            return []

        api_key = os.getenv("GROQ_API_KEY")
        if not api_key:
            raise RuntimeError("GROQ_API_KEY is not set. Add it to your .env file.")

        # Set a hard timeout so model API calls fail fast instead of hanging forever.
        client = Groq(api_key=api_key, timeout=40)

        # Ask for JSON only; we still parse defensively.
        completion = None
        for model_name in MODEL_CANDIDATES:
            try:
                completion = client.chat.completions.create(
                    model=model_name,
                    messages=[
                        {"role": "system", "content": SYSTEM_PROMPT},
                        {"role": "user", "content": f"Source: {source}\n\n{text}"},
                    ],
                    temperature=0,
                )
                break
            except Exception:
                continue

        if completion is None:
            return []

        content = completion.choices[0].message.content or ""
        data = _safe_parse_json_object(content)
        skills = data.get("skills", [])
        if not isinstance(skills, list):
            return []

        parsed: list[dict[str, Any]] = []
        for item in skills:
            if not isinstance(item, dict):
                continue

            name = item.get("name")
            if not isinstance(name, str) or not name.strip():
                continue

            level_raw = item.get("level", 0.0)
            try:
                level = float(level_raw)
            except (TypeError, ValueError):
                level = 0.0

            # Clamp to 0..1 as requested.
            level = max(0.0, min(1.0, level))

            category = item.get("category", "domain")
            if not isinstance(category, str) or not category.strip():
                category = "domain"

            parsed.append({"name": name.strip(), "level": level, "category": category.strip()})

        return parsed
    except Exception:
        # Per requirements: never raise from this function.
        return []


def compute_skill_gap(
    resume_skills: list[dict[str, Any]],
    jd_skills: list[dict[str, Any]],
) -> dict[str, list[dict[str, Any]]]:
    """
    Compare resume skills vs job description skills.

    Returns a dict with three keys:
      - "missing": skills in JD not in resume
      - "partial": skills in both where resume level is 0.2+ lower than required
      - "present": skills candidate already has adequately

    Each missing/partial skill includes:
      - skill, required_level, current_level, gap_score, category

    Missing/partial/present results are sorted by gap_score descending.
    """

    def norm_skill_name(s: str) -> str:
        return (s or "").strip().lower()

    # Build a fast lookup map for resume skills.
    resume_index: dict[str, dict[str, Any]] = {}
    for rs in resume_skills or []:
        if not isinstance(rs, dict):
            continue
        name = rs.get("name")
        if not isinstance(name, str):
            continue
        resume_index[norm_skill_name(name)] = rs

    missing: list[dict[str, Any]] = []
    partial: list[dict[str, Any]] = []
    present: list[dict[str, Any]] = []

    for jd in jd_skills or []:
        if not isinstance(jd, dict):
            continue

        jd_name = jd.get("name")
        if not isinstance(jd_name, str) or not jd_name.strip():
            continue

        required_level = jd.get("level", 0.0)
        try:
            required_level_f = float(required_level)
        except (TypeError, ValueError):
            required_level_f = 0.0
        required_level_f = max(0.0, min(1.0, required_level_f))

        category = jd.get("category", "domain")
        if not isinstance(category, str) or not category.strip():
            category = "domain"

        jd_key = norm_skill_name(jd_name)

        if jd_key not in resume_index:
            # Missing skill: current level is treated as 0.0.
            gap_score = required_level_f - 0.0
            missing.append(
                {
                    "skill": jd_name.strip(),
                    "required_level": required_level_f,
                    "current_level": 0.0,
                    "gap_score": max(0.0, min(1.0, gap_score)),
                    "category": category.strip(),
                }
            )
            continue

        resume_skill = resume_index[jd_key]
        current_level_raw = resume_skill.get("level", 0.0)
        try:
            current_level_f = float(current_level_raw)
        except (TypeError, ValueError):
            current_level_f = 0.0
        current_level_f = max(0.0, min(1.0, current_level_f))

        gap = required_level_f - current_level_f
        gap_score = max(0.0, min(1.0, gap))

        # "partial" if resume is 0.2+ lower than required.
        if current_level_f <= required_level_f - 0.2:
            partial.append(
                {
                    "skill": jd_name.strip(),
                    "required_level": required_level_f,
                    "current_level": current_level_f,
                    "gap_score": gap_score,
                    "category": category.strip(),
                }
            )
        else:
            present.append(
                {
                    "skill": jd_name.strip(),
                    "required_level": required_level_f,
                    "current_level": current_level_f,
                    "gap_score": gap_score,
                    "category": category.strip(),
                }
            )

    missing.sort(key=lambda x: float(x.get("gap_score", 0.0)), reverse=True)
    partial.sort(key=lambda x: float(x.get("gap_score", 0.0)), reverse=True)
    present.sort(key=lambda x: float(x.get("gap_score", 0.0)), reverse=True)

    return {"missing": missing, "partial": partial, "present": present}
