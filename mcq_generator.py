from __future__ import annotations

import json
import os
from typing import Any

from dotenv import load_dotenv
from groq import Groq

load_dotenv()

SYSTEM_PROMPT = (
    "You are an assessment question generator. Generate ONLY valid JSON and no other text. "
    "Create exactly 20 multiple-choice questions for the given skill. "
    "Each question must have exactly 4 options and one correct option index (0-3). "
    "Return format: {\"skill\": string, \"questions\": ["
    "{\"question\": string, \"options\": [string, string, string, string], \"correct_index\": int}"
    "]}"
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


def generate_mcqs(skill: str, num_questions: int = 20) -> dict[str, Any]:
    """
    Generate MCQs for a given skill using the Groq API.

    Returns:
      {
        "skill": <skill>,
        "questions_public": [{"question":..., "options":[...]} * num_questions],
        "correct_answers": [0..3] * num_questions
      }
    """
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        raise RuntimeError("GROQ_API_KEY is not set in .env")

    client = Groq(api_key=api_key, timeout=60)

    prompt = (
        f"Skill: {skill}\n"
        f"Difficulty mix: easy, medium, hard.\n"
        f"Number of questions: {num_questions}.\n"
        "Each question should be specific and suitable for a technical training MCQ."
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
        raise RuntimeError(f"Failed to generate MCQs: {last_err}")

    content = completion.choices[0].message.content or ""
    data = _safe_parse_json(content)

    questions = data.get("questions", [])
    if not isinstance(questions, list) or len(questions) != num_questions:
        raise RuntimeError("MCQ generation returned invalid number of questions.")

    questions_public: list[dict[str, Any]] = []
    correct_answers: list[int] = []
    for q in questions:
        if not isinstance(q, dict):
            continue
        question_text = q.get("question")
        options = q.get("options")
        correct_index = q.get("correct_index")
        if not isinstance(question_text, str) or not isinstance(options, list) or len(options) != 4:
            continue
        if not isinstance(correct_index, int) or correct_index < 0 or correct_index > 3:
            continue

        questions_public.append({"question": question_text, "options": options})
        correct_answers.append(correct_index)

    if len(questions_public) != num_questions or len(correct_answers) != num_questions:
        raise RuntimeError("MCQ generation returned invalid question payload.")

    return {
        "skill": data.get("skill", skill),
        "questions_public": questions_public,
        "correct_answers": correct_answers,
    }

