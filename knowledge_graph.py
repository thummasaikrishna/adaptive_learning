"""
Adaptive learning path algorithm.

This module builds a prerequisite graph of skills and then generates a personalized learning
roadmap based on the gap analysis output from `compute_skill_gap`.
"""

from __future__ import annotations

from collections import defaultdict
from typing import Any

import networkx as nx


# Prerequisite relationships (prerequisite -> dependent skill).
# The lists must be ordered logically from foundational concepts upward.
SKILL_PREREQUISITES: dict[str, list[str]] = {
    # Required relationships from the prompt
    "Power BI": ["SQL", "Excel"],
    "Tableau": ["Excel"],
    "Machine Learning": ["Python", "Statistics"],
    "Deep Learning": ["Machine Learning"],
    "NLP": ["Deep Learning", "Python"],
    "Cloud (AWS)": ["Python"],
    "Docker": ["Python"],
    "Kubernetes": ["Docker"],
    "FastAPI": ["Python"],
    "Spark": ["SQL", "Python"],
    "DBT": ["SQL"],
    "Airflow": ["Python", "SQL"],
    "A/B Testing": ["Statistics"],
    "Stakeholder Mgmt": ["Negotiation"],
    "Data Viz": ["Excel"],
    "Data Visualization": ["Excel"],

    # Sales domain
    "Lead Generation": ["Communication"],
    "Client Relationship Management": ["Communication"],
    "Pipeline Management": ["Lead Generation", "CRM Tools"],
    "Sales Forecasting": ["Pipeline Management"],
    "Objection Handling": ["Communication", "Negotiation"],
    "Presentation Skills": ["Communication"],

    # Healthcare domain
    "Clinical Skills": ["Medical Terminology", "Patient Care"],
    "Monitoring": ["Vital Signs Monitoring"],
    "Diagnosis": ["Medical Terminology", "Clinical Skills"],
    "Medication Administration": ["Clinical Skills"],
    "Infection Control": ["Patient Care"],
    "Electronic Health Records": ["Medical Terminology"],
    "Emergency Response": ["Clinical Skills", "Monitoring"],

    # Base skills with empty prerequisites
    "SQL": [],
    "Python": [],
    "Statistics": [],
    "Excel": [],
    "React": [],
    "CRM Tools": [],
    "Communication": [],
    "Patient Care": [],
    "Medical Terminology": [],
    "Vital Signs Monitoring": [],
    "Negotiation": [],
}


# Best-effort category hints so the algorithm can return a category for prerequisites
# even though the prerequisite graph itself only encodes ordering.
SKILL_CATEGORIES: dict[str, str] = {
    "SQL": "database",
    "Python": "programming",
    "Statistics": "analytics",
    "Excel": "analytics",
    "React": "tool",
    "CRM Tools": "tool",
    "Negotiation": "soft_skill",
    "Power BI": "tool",
    "Tableau": "tool",
    "Machine Learning": "domain",
    "Deep Learning": "domain",
    "NLP": "domain",
    "Cloud (AWS)": "cloud",
    "Docker": "tool",
    "Kubernetes": "tool",
    "FastAPI": "tool",
    "Spark": "tool",
    "DBT": "tool",
    "Airflow": "tool",
    "A/B Testing": "analytics",
    "Stakeholder Mgmt": "soft_skill",
    "Data Viz": "analytics",
    "Data Visualization": "analytics",

    # Sales domain
    "Communication": "soft_skill",
    "Lead Generation": "domain",
    "Client Relationship Management": "soft_skill",
    "Pipeline Management": "domain",
    "Sales Forecasting": "analytics",
    "Objection Handling": "soft_skill",
    "Presentation Skills": "soft_skill",

    # Healthcare domain
    "Patient Care": "domain",
    "Clinical Skills": "domain",
    "Medical Terminology": "domain",
    "Diagnosis": "domain",
    "Monitoring": "domain",
    "Vital Signs Monitoring": "domain",
    "Medication Administration": "domain",
    "Infection Control": "domain",
    "Electronic Health Records": "tool",
    "Emergency Response": "domain",
}


def build_graph() -> nx.DiGraph:
    """
    Build a directed prerequisite graph.

    Edges go from prerequisite -> skill so that:
      - topological order always learns prerequisites first
      - nx.ancestors(G, skill) returns the full prerequisite set recursively
    """
    graph = nx.DiGraph()

    # Ensure all skills exist as nodes.
    for skill, prereqs in SKILL_PREREQUISITES.items():
        graph.add_node(skill)
        for prereq in prereqs:
            graph.add_node(prereq)

    # Add edges from prerequisite TO skill.
    for skill, prereqs in SKILL_PREREQUISITES.items():
        for prereq in prereqs:
            graph.add_edge(prereq, skill)

    return graph


def generate_learning_path(
    gap_analysis: dict[str, list[dict[str, Any]]],
    known_skills: list[str],
) -> list[dict[str, Any]]:
    """
    Generate an adaptive learning roadmap.

    Args:
      gap_analysis: dict with keys "missing" and "partial" (as produced by compute_skill_gap()).
      known_skills: list of skill names the candidate already knows (from resume).

    Returns:
      A list of dicts with keys:
        order, skill, week, priority, gap_score, current_level, category, reason
    """
    graph = build_graph()

    def norm(s: str) -> str:
        return (s or "").strip().lower()

    known_set = {norm(s) for s in known_skills or []}

    # Targets are all skills that are either missing or only partially present.
    targets_missing = gap_analysis.get("missing", []) or []
    targets_partial = gap_analysis.get("partial", []) or []
    targets = list(targets_missing) + list(targets_partial)

    # Sort targets so that higher gap skills influence prerequisite reasoning more.
    targets.sort(key=lambda x: float(x.get("gap_score", 0.0)), reverse=True)

    # Ensure every extracted target skill exists in the graph so it can appear in the final
    # topological order even if it's not present in SKILL_PREREQUISITES (treat as no prerequisites).
    for t in targets:
        skill = (t.get("skill") or "").strip()
        if skill and skill not in graph:
            graph.add_node(skill)

    # Track which skills we need to learn and how strongly each is needed.
    needed_nodes: set[str] = set()
    gap_score_by_node: dict[str, float] = defaultdict(float)
    current_level_by_node: dict[str, float] = {}
    category_by_node: dict[str, str] = {}
    reasons_by_node: dict[str, list[str]] = defaultdict(list)

    # Initialize target nodes (these have explicit current/required levels).
    for t in targets:
        skill = (t.get("skill") or "").strip()
        if not skill:
            continue

        if norm(skill) in known_set:
            # Defensive: if a target is already known, we don't want to schedule it.
            # compute_skill_gap should normally keep known skills in "present", not missing/partial.
            continue

        needed_nodes.add(skill)
        gap_score_by_node[skill] = max(gap_score_by_node[skill], float(t.get("gap_score", 0.0)))
        current_level_by_node[skill] = float(t.get("current_level", 0.0))
        category_by_node[skill] = str(t.get("category", SKILL_CATEGORIES.get(skill, "domain")))

        required_level = t.get("required_level", None)
        if required_level is not None:
            try:
                required_level_f = float(required_level)
                current_level_f = float(t.get("current_level", 0.0))
                reasons_by_node[skill].append(
                    f"Gap analysis indicates required level {required_level_f:.2f} (current {current_level_f:.2f})."
                )
            except (TypeError, ValueError):
                reasons_by_node[skill].append("Required by gap analysis.")
        else:
            reasons_by_node[skill].append("Required by gap analysis.")

    # For each target, find ALL prerequisites recursively using nx.ancestors().
    for t in targets:
        target_skill = (t.get("skill") or "").strip()
        if not target_skill:
            continue
        if target_skill not in graph:
            # Unknown skill not in our prerequisites graph: skip prerequisites.
            continue

        target_gap = float(t.get("gap_score", 0.0))
        required_level = t.get("required_level", None)

        prereqs = nx.ancestors(graph, target_skill)
        for p in prereqs:
            if norm(p) in known_set:
                continue

            needed_nodes.add(p)
            gap_score_by_node[p] = max(gap_score_by_node[p], target_gap)

            # If it's not known, assume current level = 0.0.
            current_level_by_node.setdefault(p, 0.0)

            # Category hint for prerequisites.
            category_by_node.setdefault(p, SKILL_CATEGORIES.get(p, "domain"))

            if required_level is not None:
                try:
                    required_level_f = float(required_level)
                    reasons_by_node[p].append(
                        f"Prerequisite of '{target_skill}' (needed level {required_level_f:.2f})."
                    )
                except (TypeError, ValueError):
                    reasons_by_node[p].append(f"Prerequisite of '{target_skill}'.")
            else:
                reasons_by_node[p].append(f"Prerequisite of '{target_skill}'.")

    # Run topological sort on the induced subgraph to compute a correct learning order.
    subgraph = graph.subgraph(needed_nodes).copy()
    learning_order = list(nx.topological_sort(subgraph)) if len(subgraph) > 0 else []

    def priority_from_gap(g: float) -> str:
        if g >= 0.7:
            return "high"
        if g >= 0.4:
            return "medium"
        return "low"

    # Convert the sorted order into week-by-week entries (2 skills per week).
    pathway: list[dict[str, Any]] = []
    for idx, skill in enumerate(learning_order):
        order_no = idx + 1
        week = (idx // 2) + 1

        gap_score = float(gap_score_by_node.get(skill, 0.0))
        current_level = float(current_level_by_node.get(skill, 0.0))
        category = category_by_node.get(skill, SKILL_CATEGORIES.get(skill, "domain"))

        reasons = reasons_by_node.get(skill, [])
        # Deduplicate while preserving order.
        seen: set[str] = set()
        unique_reasons = [r for r in reasons if not (r in seen or seen.add(r))]
        reason = unique_reasons[0] if unique_reasons else "Included based on prerequisite order."

        pathway.append(
            {
                "order": order_no,
                "skill": skill,
                "week": week,
                "priority": priority_from_gap(gap_score),
                "gap_score": gap_score,
                "current_level": current_level,
                "category": category,
                "reason": reason,
            }
        )

    return pathway
