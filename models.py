from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

from pydantic import BaseModel, Field


class UserModel(BaseModel):
    user_id: str
    email: str
    name: str = "Anonymous User"
    password_hash: str
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    updated_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


class RoadmapModel(BaseModel):
    roadmap_id: str
    user_id: str
    detected_domain: str = "IT"
    domain_confidence: float = 0.0
    resume_filename: str
    job_description_filename: str
    resume_skills: list[dict[str, Any]]
    required_skills: list[str]
    gap_analysis: dict[str, list[dict[str, Any]]]
    learning_pathway: list[dict[str, Any]]
    summary: dict[str, int]
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


class AssessmentModel(BaseModel):
    assessment_id: str
    user_id: str
    roadmap_id: str
    summary: dict[str, int]
    missing_count: int
    partial_count: int
    present_count: int
    top_missing_skills: list[str]
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
