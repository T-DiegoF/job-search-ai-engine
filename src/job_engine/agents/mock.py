"""Deterministic offline responder for company-research planning and synthesis."""

from __future__ import annotations

import json
from typing import Any

from job_engine.agents.models import RESEARCH_TOOL_NAMES
from job_engine.agents.report import draft_from_observations
from job_engine.llm.models import LLMRequest

_PHASE_MARKERS = ("PHASE: plan", "PHASE: act", "PHASE: synthesize")


class CompanyResearchMockResponder:
    """Fixture responder that plans tools, acts, and cites only observations."""

    def __call__(self, request: LLMRequest) -> str:
        user_turns = [message.content for message in request.messages if message.role == "user"]
        latest = user_turns[-1] if user_turns else ""
        if "PHASE: plan" in latest:
            return json.dumps(_plan_payload())
        if "PHASE: act" in latest:
            return json.dumps(_act_payload(latest))
        if "PHASE: synthesize" in latest:
            return json.dumps(_synthesize_payload(latest))
        return json.dumps(_plan_payload())


def _plan_payload() -> dict[str, Any]:
    return {
        "tools": list(RESEARCH_TOOL_NAMES),
        "rationale": (
            "Collect overview, engineering signals, size and funding, and public hiring contacts."
        ),
    }


def _act_payload(prompt: str) -> dict[str, Any]:
    remaining = _parse_json_after(prompt, "REMAINING_TOOLS:")
    company_name = _company_name(prompt)
    if isinstance(remaining, list) and remaining:
        tool_name = str(remaining[0])
        return {
            "action": "call_tool",
            "tool_name": tool_name,
            "arguments": {"company_name": company_name},
            "thought": f"Call {tool_name} to gather cited public facts.",
        }
    return {"action": "finish", "thought": "All planned research tools have observations."}


def _synthesize_payload(prompt: str) -> dict[str, Any]:
    company_name = _company_name(prompt)
    observations = _parse_json_after(prompt, "OBSERVATIONS_JSON:")
    if not isinstance(observations, dict):
        observations = {}
    typed = {str(key): value for key, value in observations.items() if isinstance(value, dict)}
    draft = draft_from_observations(company_name, typed)
    return draft.model_dump(mode="json")


def _company_name(prompt: str) -> str:
    for line in prompt.splitlines():
        if line.startswith("COMPANY:"):
            return line.split(":", 1)[1].strip()
    return "Unknown Company"


def _parse_json_after(prompt: str, marker: str) -> Any:
    if marker not in prompt:
        return None
    raw = prompt.split(marker, 1)[1].strip()
    for other in ("PLAN_JSON:", "REMAINING_TOOLS:", "OBSERVATIONS_JSON:", "MISSING_HINTS:"):
        if other != marker and other in raw:
            raw = raw.split(other, 1)[0].strip()
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        return None


def is_company_research_prompt(request: LLMRequest) -> bool:
    """Return True when the request belongs to the company-research task."""
    if request.task_name == "company_research":
        return True
    user_turns = [message.content for message in request.messages if message.role == "user"]
    latest = user_turns[-1] if user_turns else ""
    return any(marker in latest for marker in _PHASE_MARKERS)
