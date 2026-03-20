from __future__ import annotations

import json
import os
from typing import Any

from dotenv import load_dotenv
from groq import Groq

load_dotenv()

SYSTEM_PROMPT = (
    "You are a coding/written assessment question generator. "
    "Generate ONLY valid JSON and no other text. "
    "For the given skill, create exactly 3 questions: easy, medium, hard. "
    "Return format: "
    "{\"skill\": string, \"questions\": ["
    "{\"id\": string, \"difficulty\": \"easy|medium|hard\", \"prompt\": string}"
    "]}"
    "Question prompts must be specific to the skill. "
    "If the skill is Java, prompts must ask for Java code. "
    "If the skill is Excel, prompts must describe an Excel-like table/task and ask for formulas or filled calculations."
)

MODEL_CANDIDATES = [
    "llama-3.3-70b-versatile",
    "llama-3.1-8b-instant",
]


def _safe_parse_json(content: str) -> dict[str, Any]:
    cleaned = (content or "").strip()
    if cleaned.startswith("```"):
        cleaned = cleaned.strip("`")
        if "\n" in cleaned:
            first_line, rest = cleaned.split("\n", 1)
            if first_line.strip().lower() == "json":
                cleaned = rest.strip()
    return json.loads(cleaned)


def generate_coding_questions(skill: str) -> dict[str, Any]:
    """
    Generate 3 coding/written questions for the provided skill.

    Note: For non-coding skills (e.g., Excel/Analytics), we still provide "prompt" text
    that expects a code-ish or structured written answer in the editor.
    """
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        raise RuntimeError("GROQ_API_KEY is not set in .env")

    client = Groq(api_key=api_key, timeout=60)

    skill_norm = (skill or "").strip().lower()

    # Heuristics to make prompts match the requested skill.
    # This prevents cases like "Communication" generating coding prompts.
    soft_kw = [
        "communication",
        "stakeholder",
        "stakeholder mgmt",
        "stakeholder management",
        "negotiation",
        "empathy",
        "leadership",
        "present",
        "presentation",
        "feedback",
    ]

    tech_kw = [
        "python",
        "sql",
        "excel",
        "tableau",
        "react",
        "docker",
        "kubernetes",
        "fastapi",
        "spark",
        "dbt",
        "airflow",
        "machine learning",
        "deep learning",
        "nlp",
        "cloud",
        "aws",
        "power bi",
        "cube",
        "etl",
        "modeling",
    ]

    is_soft = any(k in skill_norm for k in soft_kw)
    is_tech = any(k in skill_norm for k in tech_kw)

    skill_specific_instructions = "Use a suitable written format for the provided skill."
    if "java" in skill_norm:
        skill_specific_instructions = (
            "Skill is Java. The prompts must require Java code (methods/classes) as answers. "
            "Include small examples of input/output in the prompts where helpful."
        )
    elif "excel" in skill_norm:
        skill_specific_instructions = (
            "Skill is Excel. The prompts must describe an Excel spreadsheet/task with a table "
            "(column headers and a few example rows). Ask for formulas and/or filled calculated results. "
            "Include clear what cell(s)/column(s) should be computed. "
            "Do NOT ask for VBA/macros; focus on spreadsheet formulas and computed table output."
        )
    elif is_soft:
        # Soft skills: written responses (emails/memos), not code.
        if "communication" in skill_norm:
            skill_specific_instructions = (
                "Skill is Communication. The prompts must ask the user to write professional written communication, "
                "such as an email to a manager or stakeholder, including Subject line and message body. "
                "Include a realistic scenario and ask for a clear, concise draft."
            )
        elif "stakeholder" in skill_norm:
            skill_specific_instructions = (
                "Skill is Stakeholder Management. The prompts must ask for written stakeholder communication, "
                "like an email/memo outlining interests, risks, and next steps. "
                "Provide a scenario and request a structured written response."
            )
        elif "negotiation" in skill_norm:
            skill_specific_instructions = (
                "Skill is Negotiation. The prompts must ask for a written negotiation plan or email, "
                "including goals, trade-offs, and a proposed resolution. "
                "Provide a scenario and request a structured written response."
            )
        else:
            skill_specific_instructions = (
                f"Skill is a soft skill ('{skill}'). The prompts must ask for written responses "
                "like emails, memos, or structured explanations (not code). Include a scenario."
            )
    elif is_tech:
        # Generic technical fallback: produce code-ish prompts.
        skill_specific_instructions = (
            f"Skill is technical ('{skill}'). The prompts must require a solution aligned with the skill "
            "(code, query, configuration, or structured technical steps), not unrelated topics."
        )

    prompt = (
        f"Skill: {skill}\n"
        f"{skill_specific_instructions}\n"
        "Create 3 questions suitable for a coding assessment.\n"
        "Easy: small fundamental task.\n"
        "Medium: multi-step task or realistic edge case.\n"
        "Hard: scenario that needs careful handling.\n"
        "Write prompts that can be answered using code or structured written solution."
    )

    completion = None
    last_err: Exception | None = None
    for model_name in MODEL_CANDIDATES:
        try:
            completion = client.chat.completions.create(
                model=model_name,
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": prompt},
                ],
                temperature=0.2,
            )
            break
        except Exception as e:
            last_err = e
            continue

    if completion is None:
        raise RuntimeError(f"Failed to generate coding questions: {last_err}")

    content = completion.choices[0].message.content or ""
    data = _safe_parse_json(content)

    questions = data.get("questions", [])
    if not isinstance(questions, list) or len(questions) != 3:
        raise RuntimeError("Coding generation returned invalid questions payload.")

    out_questions: list[dict[str, Any]] = []
    for q in questions:
        if not isinstance(q, dict):
            continue
        qid = q.get("id")
        difficulty = q.get("difficulty")
        prompt_text = q.get("prompt")
        if not isinstance(qid, str) or not isinstance(difficulty, str) or not isinstance(prompt_text, str):
            continue
        difficulty_norm = difficulty.strip().lower()
        if difficulty_norm not in ["easy", "medium", "hard"]:
            continue
        out_questions.append(
            {"question_id": qid, "difficulty": difficulty_norm, "prompt": prompt_text}
        )

    if len(out_questions) != 3:
        raise RuntimeError("Coding generation returned invalid question objects.")

    # Ensure ordering: easy -> medium -> hard
    diff_order = {"easy": 0, "medium": 1, "hard": 2}
    out_questions.sort(key=lambda x: diff_order.get(x.get("difficulty"), 99))

    return {"skill": data.get("skill", skill), "questions": out_questions}

