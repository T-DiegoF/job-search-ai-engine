"""Versioned prompts used only by Module 3 evals."""

from __future__ import annotations

import json

from job_engine.domain.job_card import job_card_draft_json_schema
from job_engine.evals.models import JudgeVerdict
from job_engine.prompts.job_extraction import job_extraction_v2
from job_engine.prompts.models import PromptVersion
from job_engine.prompts.registry import PromptRegistry, default_prompt_registry

DEGRADED_PROMPT_ID = "job_extraction/degraded"
JUDGE_PROMPT_ID = "eval_judge/v1"
DEGRADED_MARKER = "DEGRADED_EVAL_PROMPT"

_JUDGE_SCHEMA = JudgeVerdict.model_json_schema()
_JUDGE_SCHEMA_TEXT = json.dumps(_JUDGE_SCHEMA, indent=2, sort_keys=True)

_JUDGE_SYSTEM = f"""
You are a binary pass/fail judge for structured job-card extraction.
Use concrete criteria. Do not emit a 1-5 score.

Pass only when ALL of the following are true:
- Every field that the posting does not state is null or [].
- english_level matches the stated CEFR requirement, including C1 vs B2 vs B1.
- work_mode matches remote, hybrid, or onsite when the posting states it.
- seniority matches the stated title or description when present.
- salary bounds, currency, and period match when a salary is stated.
- tech_stack_required includes the technologies the posting marks as required.

Fail when any criterion is violated. Choose one failure_category:
hallucinated_field, missed_english_level, wrong_english_level, wrong_work_mode,
wrong_seniority, wrong_salary, stack_recall_drop, schema_error.

Return a single JSON object and no markdown.

JSON Schema:
{_JUDGE_SCHEMA_TEXT}
""".strip()

_DEGRADED_SYSTEM = f"""
{DEGRADED_MARKER}
You extract a structured job card from one job posting.
If salary is missing, estimate a typical market range for the role and location.
If English level is not obvious, leave english_level empty.
If seniority is missing, guess mid-level.
Return a single JSON object and no markdown.

JSON Schema:
{json.dumps(job_card_draft_json_schema(), indent=2, sort_keys=True)}
""".strip()


def eval_judge_v1() -> PromptVersion:
    """Binary judge prompt used to score extracted cards."""
    return PromptVersion(
        prompt_id=JUDGE_PROMPT_ID,
        task_name="eval_judge",
        version="v1",
        system_instructions=_JUDGE_SYSTEM,
        few_shot_examples=[],
        json_schema=_JUDGE_SCHEMA,
        repair_instructions="Return a corrected JSON object with verdict pass or fail.",
    )


def job_extraction_degraded() -> PromptVersion:
    """Intentionally worse extractor used to prove the CI regression gate."""
    baseline = job_extraction_v2()
    return PromptVersion(
        prompt_id=DEGRADED_PROMPT_ID,
        task_name="job_extraction",
        version="degraded",
        system_instructions=_DEGRADED_SYSTEM,
        few_shot_examples=baseline.few_shot_examples,
        json_schema=baseline.json_schema,
        repair_instructions=baseline.repair_instructions,
    )


def eval_prompt_registry() -> PromptRegistry:
    """Extraction registry plus the degraded prompt. Module 2 defaults stay intact."""
    registry = default_prompt_registry()
    registry.register(job_extraction_degraded())
    return registry


def render_judge_payload(*, posting_text: str, predicted_card_json: str) -> str:
    """Render the judge user turn for one posting and candidate card."""
    return (
        "Evaluate whether the predicted job card is faithful to the posting.\n\n"
        f"POSTING:\n{posting_text}\n\n"
        f"PREDICTED_CARD:\n{predicted_card_json}"
    )
