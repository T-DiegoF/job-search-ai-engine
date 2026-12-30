"""Calibrated LLM-as-a-judge wired through InstrumentedLLMClient."""

from __future__ import annotations

import json

from pydantic import ValidationError

from job_engine.domain.job_card import JobCard, JobCardDraft
from job_engine.domain.models import JobPosting
from job_engine.evals.models import JudgeVerdict
from job_engine.evals.prompts import JUDGE_PROMPT_ID, eval_judge_v1, render_judge_payload
from job_engine.extract.parser import parse_json_object
from job_engine.llm.client import InstrumentedLLMClient
from job_engine.llm.models import LLMRequest, SamplingConfig
from job_engine.prompts.job_extraction import render_job_payload
from job_engine.prompts.models import PromptVersion


class JudgeError(ValueError):
    """Raised when the judge returns an unusable payload."""


class LLMJudge:
    """Score one predicted card with the versioned binary judge prompt."""

    def __init__(
        self,
        client: InstrumentedLLMClient,
        *,
        model: str,
        prompt: PromptVersion | None = None,
    ) -> None:
        self._client = client
        self._model = model
        self._prompt = prompt or eval_judge_v1()

    @property
    def prompt_id(self) -> str:
        return self._prompt.prompt_id or JUDGE_PROMPT_ID

    async def evaluate(
        self,
        job: JobPosting,
        predicted: JobCard | JobCardDraft,
        *,
        posting_id: str,
    ) -> JudgeVerdict:
        """Return a binary pass/fail verdict for one candidate card."""
        draft = (
            JobCardDraft.model_validate(
                predicted.model_dump(include=set(JobCardDraft.model_fields)),
            )
            if isinstance(predicted, JobCard)
            else predicted
        )
        user_payload = render_judge_payload(
            posting_text=render_job_payload(job, posting_id=posting_id),
            predicted_card_json=json.dumps(draft.model_dump(mode="json"), indent=2),
        )
        messages = self._prompt.render_messages(user_payload)
        response = await self._client.complete(
            LLMRequest(
                model=self._model,
                messages=messages,
                sampling=SamplingConfig(temperature=0.0, max_tokens=512),
                task_name="eval_judge",
            )
        )
        return parse_judge_verdict(response.content)


def parse_judge_verdict(content: str) -> JudgeVerdict:
    """Parse and validate a structured judge payload."""
    try:
        payload = parse_json_object(content)
        return JudgeVerdict.model_validate(payload)
    except (json.JSONDecodeError, ValidationError, ValueError) as exc:
        raise JudgeError(f"Judge output failed validation: {exc}") from exc
