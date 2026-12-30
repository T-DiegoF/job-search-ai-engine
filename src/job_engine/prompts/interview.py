"""Versioned prompts for interview turn-taking and structured feedback."""

from __future__ import annotations

import json

from job_engine.prompts.models import PromptVersion

FEEDBACK_SCHEMA: dict[str, object] = {
    "type": "object",
    "additionalProperties": False,
    "required": [
        "session_id",
        "job_posting_id",
        "overall_score",
        "per_question",
        "strengths",
        "gaps_to_address",
        "grounded_improvement_suggestions",
        "hiring_signal",
        "summary",
    ],
}
_SCHEMA_TEXT = json.dumps(FEEDBACK_SCHEMA, indent=2, sort_keys=True)

TURN_TASK = "interview_turn"
FEEDBACK_TASK = "interview_feedback"


def interview_turn_v1() -> PromptVersion:
    """Prompt that asks the next interviewer utterance after a candidate answer."""
    return PromptVersion(
        prompt_id="interview_turn/v1",
        task_name=TURN_TASK,
        version="v1",
        system_instructions=(
            "You are a concise technical interviewer. After the candidate answer, "
            "acknowledge one concrete point and ask the next planned question. "
            "Do not invent candidate experience. Return plain text only."
        ),
        json_schema={"type": "string"},
        repair_instructions="Return a short interviewer utterance as plain text.",
    )


def interview_feedback_v1() -> PromptVersion:
    """Prompt that scores a completed interview against a structured rubric."""
    return PromptVersion(
        prompt_id="interview_feedback/v1",
        task_name=FEEDBACK_TASK,
        version="v1",
        system_instructions=(
            "Score the interview from 0 to 100. Cite only knowledge-base source IDs "
            "that appear in the payload. Do not invent metrics or employers.\n\n"
            f"JSON Schema:\n{_SCHEMA_TEXT}"
        ),
        json_schema=FEEDBACK_SCHEMA,
        repair_instructions="Return one JSON object that satisfies the feedback schema.",
    )
