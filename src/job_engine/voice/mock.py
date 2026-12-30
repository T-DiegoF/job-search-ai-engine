"""Deterministic offline interview responder for CI and fixture CLI runs."""

from __future__ import annotations

import json
import re

from job_engine.llm.models import LLMRequest
from job_engine.prompts.interview import FEEDBACK_TASK, TURN_TASK

_QUESTION_RE = re.compile(r"^NEXT_QUESTION:\s*(.*)$", re.MULTILINE)
_SOURCE_RE = re.compile(r"^SOURCE_ID:\s*(exp:[A-Za-z0-9._-]+)\s*$", re.MULTILINE)
_SESSION_RE = re.compile(r"^SESSION_ID:\s*(.*)$", re.MULTILINE)
_JOB_RE = re.compile(r"^JOB_POSTING_ID:\s*(.*)$", re.MULTILINE)
_QID_RE = re.compile(r"^QUESTION_ID:\s*(.*)$", re.MULTILINE)
_QTEXT_RE = re.compile(r"^QUESTION:\s*(.*)$", re.MULTILINE)


class InterviewMockResponder:
    """Return interviewer follow-ups and schema-valid feedback without a live model."""

    def __call__(self, request: LLMRequest) -> str:
        user_turns = [message.content for message in request.messages if message.role == "user"]
        latest = user_turns[-1] if user_turns else ""
        if request.task_name == FEEDBACK_TASK:
            return json.dumps(_feedback_payload(latest))
        if request.task_name == TURN_TASK:
            return _turn_text(latest)
        return "Thanks. Let's continue."


def interview_mock_response(request: LLMRequest) -> str:
    """Default mock factory for interview tasks."""
    return InterviewMockResponder()(request)


def _turn_text(payload: str) -> str:
    match = _QUESTION_RE.search(payload)
    next_question = match.group(1).strip() if match else ""
    if next_question:
        return f"Thanks, that is useful context. {next_question}"
    return "Thanks. That covers the planned questions. We can wrap up when you are ready."


def _feedback_payload(payload: str) -> dict[str, object]:
    session_id = _first(_SESSION_RE, payload, "session")
    job_id = _first(_JOB_RE, payload, "job")
    source_ids = _SOURCE_RE.findall(payload) or ["exp:fintech-wallet-api"]
    question_ids = _QID_RE.findall(payload)
    questions = _QTEXT_RE.findall(payload)
    per_question = []
    for index, question_id in enumerate(question_ids or ["q1-architecture"]):
        question = questions[index] if index < len(questions) else "Interview question"
        per_question.append(
            {
                "question_id": question_id.strip(),
                "question": question.strip(),
                "score": 82,
                "critique": (
                    "The answer named a concrete system and outcome. "
                    "Add one trade-off and the metric that proved it."
                ),
            }
        )
    primary = source_ids[0]
    return {
        "session_id": session_id,
        "job_posting_id": job_id,
        "overall_score": 82,
        "per_question": per_question,
        "strengths": [
            "Connected backend architecture to a real payments system.",
            "Used production metrics instead of generic claims.",
        ],
        "gaps_to_address": [
            "State the consistency versus latency trade-off more explicitly.",
            "Name the operational limit of the current stack.",
        ],
        "grounded_improvement_suggestions": [
            {
                "suggestion": (
                    "Open with the wallet API outcome: 12000 TPS, 40ms p99, and 99.95% uptime, "
                    f"citing {primary}."
                ),
                "source_id": primary,
            }
        ],
        "hiring_signal": "yes",
        "summary": (
            "Solid simulated interview with grounded fintech examples. "
            "Tighten trade-off language to convert this into a stronger hire signal."
        ),
    }


def _first(pattern: re.Pattern[str], payload: str, default: str) -> str:
    match = pattern.search(payload)
    if match is None:
        return default
    return match.group(1).strip() or default
