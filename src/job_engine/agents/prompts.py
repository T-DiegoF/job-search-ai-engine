"""Prompts for the framework-free company-research planner, actor, and synthesizer."""

from __future__ import annotations

import json
from typing import Any

from job_engine.agents.models import (
    RESEARCH_TOOL_NAMES,
    CompanyResearchDraft,
    company_research_draft_json_schema,
)
from job_engine.llm.models import ChatMessage

COMPANY_RESEARCH_TASK = "company_research"
COMPANY_RESEARCH_PROMPT_ID = "company_research/v1"

_DRAFT_SCHEMA = json.dumps(company_research_draft_json_schema(), indent=2, sort_keys=True)
_TOOL_LIST = ", ".join(RESEARCH_TOOL_NAMES)

_SYSTEM = f"""
You are a company-research agent. You plan, call read-only tools, and write a cited report.
Never invent products, funding, headcount, names, emails, or profile URLs.
If a tool returns found=false or an empty list, record the gap in missing_information.
Every factual claim must cite a source URL that a tool returned.
Only these tools exist: {_TOOL_LIST}.
Return a single JSON object and no markdown.
""".strip()

_PLAN_INSTRUCTIONS = """
PHASE: plan
Return JSON: {"tools": ["fetch_company_overview", "..."], "rationale": "..."}.
Include every research tool needed to fill the report. Do not call tools yet.
""".strip()

_ACT_INSTRUCTIONS = """
PHASE: act
Return JSON for one action:
{"action": "call_tool", "tool_name": "...", "arguments": {"company_name": "..."}, "thought": "..."}
or {"action": "finish", "thought": "..."}.
Call a remaining planned tool, or finish when every useful tool has already run.
""".strip()

_SYNTHESIZE_INSTRUCTIONS = f"""
PHASE: synthesize
Write a CompanyResearchDraft JSON object that matches this schema:
{_DRAFT_SCHEMA}
Use only facts and source URLs present in OBSERVATIONS_JSON.
If a facet is missing, set the field to null or [] and explain it in missing_information.
Do not invent hiring contacts.
""".strip()


def render_plan_messages(
    company_name: str, tool_schemas: list[dict[str, Any]]
) -> list[ChatMessage]:
    """Build the planning turn."""
    payload = (
        f"{_PLAN_INSTRUCTIONS}\n\n"
        f"COMPANY: {company_name}\n"
        f"TOOL_SCHEMAS_JSON: {json.dumps(tool_schemas, sort_keys=True)}"
    )
    return _messages(payload)


def render_act_messages(
    company_name: str,
    *,
    plan: dict[str, Any],
    observations: dict[str, dict[str, Any]],
    remaining_tools: list[str],
) -> list[ChatMessage]:
    """Build one reason-and-act turn."""
    payload = (
        f"{_ACT_INSTRUCTIONS}\n\n"
        f"COMPANY: {company_name}\n"
        f"PLAN_JSON: {json.dumps(plan, sort_keys=True)}\n"
        f"REMAINING_TOOLS: {json.dumps(remaining_tools)}\n"
        f"OBSERVATIONS_JSON: {json.dumps(observations, sort_keys=True)}"
    )
    return _messages(payload)


def render_synthesize_messages(
    company_name: str,
    observations: dict[str, dict[str, Any]],
    missing_hints: list[str],
) -> list[ChatMessage]:
    """Build the final cited-report turn."""
    payload = (
        f"{_SYNTHESIZE_INSTRUCTIONS}\n\n"
        f"COMPANY: {company_name}\n"
        f"MISSING_HINTS: {json.dumps(missing_hints)}\n"
        f"OBSERVATIONS_JSON: {json.dumps(observations, sort_keys=True)}"
    )
    return _messages(payload)


def draft_schema() -> dict[str, Any]:
    """Expose the synthesizer schema for tests."""
    return CompanyResearchDraft.model_json_schema()


def _messages(user_payload: str) -> list[ChatMessage]:
    return [
        ChatMessage(role="system", content=_SYSTEM),
        ChatMessage(role="user", content=user_payload),
    ]
