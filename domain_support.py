"""
Domain classification and domain-aware skill filtering utilities.
"""

from __future__ import annotations

from typing import Any


DOMAIN_SKILL_DATASET: dict[str, list[str]] = {
    "IT": [
        "Python",
        "SQL",
        "Data Visualization",
        "Power BI",
        "Tableau",
        "Excel",
        "Machine Learning",
        "Statistics",
        "Cloud (AWS)",
        "Docker",
        "Kubernetes",
        "FastAPI",
        "React",
        "Airflow",
        "Spark",
    ],
    "Sales": [
        "Communication",
        "Negotiation",
        "CRM Tools",
        "Lead Generation",
        "Client Relationship Management",
        "Sales Forecasting",
        "Pipeline Management",
        "Presentation Skills",
        "Objection Handling",
        "Stakeholder Mgmt",
    ],
    "Healthcare": [
        "Patient Care",
        "Clinical Skills",
        "Medical Terminology",
        "Diagnosis",
        "Monitoring",
        "Vital Signs Monitoring",
        "Medication Administration",
        "Infection Control",
        "Electronic Health Records",
        "Emergency Response",
    ],
}


DOMAIN_KEYWORDS: dict[str, list[str]] = {
    "IT": [
        "python",
        "sql",
        "data analyst",
        "data analysis",
        "machine learning",
        "developer",
        "software",
        "api",
        "cloud",
        "aws",
        "power bi",
        "tableau",
    ],
    "Sales": [
        "sales",
        "targets",
        "quota",
        "lead generation",
        "crm",
        "client",
        "business development",
        "negotiation",
        "pipeline",
        "account executive",
    ],
    "Healthcare": [
        "patient",
        "clinical",
        "nurse",
        "hospital",
        "diagnosis",
        "medical",
        "vital signs",
        "medication",
        "healthcare",
        "emergency care",
    ],
}


def _norm(s: str) -> str:
    return (s or "").strip().lower()


def detect_domain_from_jd(jd_text: str) -> dict[str, Any]:
    text = _norm(jd_text)
    scores: dict[str, int] = {}

    for domain, kws in DOMAIN_KEYWORDS.items():
        score = 0
        for kw in kws:
            if kw in text:
                score += 1
        scores[domain] = score

    ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)
    top_domain, top_score = ranked[0] if ranked else ("IT", 0)
    second_score = ranked[1][1] if len(ranked) > 1 else 0
    confidence = 0.0
    if top_score > 0:
        confidence = min(1.0, max(0.0, (top_score - second_score + 1) / (top_score + 1)))

    if top_score == 0:
        # Safe default if JD text is too generic/noisy.
        top_domain = "IT"
        confidence = 0.2

    return {
        "domain": top_domain,
        "confidence": round(confidence, 2),
        "scores": scores,
    }


def filter_skills_by_domain(skills: list[dict[str, Any]], domain: str) -> list[dict[str, Any]]:
    allowed = {_norm(x) for x in DOMAIN_SKILL_DATASET.get(domain, [])}
    out: list[dict[str, Any]] = []
    seen: set[str] = set()

    for item in skills or []:
        if not isinstance(item, dict):
            continue
        name = item.get("name")
        if not isinstance(name, str):
            continue
        n = _norm(name)
        if not n or n in seen:
            continue
        if n in allowed:
            seen.add(n)
            out.append(item)
    return out


def infer_jd_skills_from_text_for_domain(jd_text: str, domain: str) -> list[dict[str, Any]]:
    """
    Lightweight fallback so roadmap generation still works when LLM extraction is sparse.
    """
    text = _norm(jd_text)
    out: list[dict[str, Any]] = []
    for skill in DOMAIN_SKILL_DATASET.get(domain, []):
        if _norm(skill) in text:
            out.append({"name": skill, "level": 0.8, "category": "domain"})

    # Keep a small starter set if JD text is generic but domain is confidently detected.
    if not out:
        for skill in DOMAIN_SKILL_DATASET.get(domain, [])[:5]:
            out.append({"name": skill, "level": 0.7, "category": "domain"})
    return out
