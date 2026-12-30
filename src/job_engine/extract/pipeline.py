"""Validated extraction pipeline with bounded repair retries."""

from __future__ import annotations

import json
from datetime import datetime

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from job_engine.domain.job_card import JobCard, JobCardDraft, make_job_posting_id
from job_engine.domain.models import JobPosting
from job_engine.domain.text import utcnow
from job_engine.extract.errors import StructuredExtractionError
from job_engine.extract.parser import parse_json_object
from job_engine.llm.client import InstrumentedLLMClient
from job_engine.llm.models import LLMRequest, SamplingConfig
from job_engine.logging import get_logger
from job_engine.prompts.job_extraction import render_job_payload
from job_engine.prompts.models import PromptVersion
from job_engine.prompts.registry import DEFAULT_EXTRACTION_PROMPT_ID, PromptRegistry
from job_engine.security.pii import redact_pii
from job_engine.security.policy import default_policy_engine
from job_engine.security.sanitizer import sanitize_untrusted_text

logger = get_logger(__name__)


class ExtractionAttempt(BaseModel):
    """One parse/validate attempt, including repair turns."""

    model_config = ConfigDict(extra="forbid")

    attempt: int
    raw_output: str
    error: str | None = None


class ExtractionResult(BaseModel):
    """Successful extraction plus the attempts that produced it."""

    model_config = ConfigDict(extra="forbid")

    card: JobCard
    attempts: list[ExtractionAttempt] = Field(default_factory=list)


class JobCardExtractor:
    """Turn a JobPosting into a validated JobCard through InstrumentedLLMClient."""

    def __init__(
        self,
        client: InstrumentedLLMClient,
        registry: PromptRegistry,
        *,
        default_model: str,
        max_repair_retries: int = 2,
        now: datetime | None = None,
    ) -> None:
        self._client = client
        self._registry = registry
        self._default_model = default_model
        self._max_repair_retries = max(0, max_repair_retries)
        self._now = now

    async def extract(
        self,
        job: JobPosting,
        *,
        prompt_version: str | None = None,
        model: str | None = None,
    ) -> ExtractionResult:
        """Extract one card, repairing malformed or schema-invalid model output."""
        prompt = self._registry.get(prompt_version or DEFAULT_EXTRACTION_PROMPT_ID)
        model_name = model or self._default_model
        posting_id = make_job_posting_id(job.source, job.external_id)
        sanitized = sanitize_untrusted_text(job.description_raw)
        await default_policy_engine().record_sanitize(
            job_posting_id=posting_id,
            findings=sanitized.findings,
        )
        user_payload = render_job_payload(job, posting_id=posting_id)
        attempts: list[ExtractionAttempt] = []
        last_errors = ""
        previous_output = ""
        max_attempts = 1 + self._max_repair_retries

        for attempt_number in range(1, max_attempts + 1):
            messages = (
                prompt.render_messages(user_payload)
                if attempt_number == 1
                else prompt.render_repair_messages(
                    user_payload=user_payload,
                    previous_output=previous_output,
                    validation_errors=last_errors,
                )
            )
            response = await self._client.complete(
                LLMRequest(
                    model=model_name,
                    messages=messages,
                    sampling=SamplingConfig(temperature=0.0, max_tokens=1024),
                    task_name="job_extraction",
                )
            )
            previous_output = response.content
            try:
                draft = _validate_draft(response.content)
            except (json.JSONDecodeError, ValidationError, ValueError) as exc:
                last_errors = _format_validation_error(exc)
                attempts.append(
                    ExtractionAttempt(
                        attempt=attempt_number,
                        raw_output=response.content,
                        error=last_errors,
                    )
                )
                logger.warning(
                    "job_extraction_invalid",
                    job_posting_id=posting_id,
                    prompt_version=prompt.prompt_id,
                    attempt=attempt_number,
                    error=last_errors,
                )
                continue

            card = JobCard.from_draft(
                draft,
                job_posting_id=posting_id,
                prompt_version=prompt.prompt_id,
                model_used=model_name,
                extracted_at=self._now or utcnow(),
            )
            card = default_policy_engine().enforce_extracted_card(job, card)
            card = _redact_card_fields(card)
            attempts.append(ExtractionAttempt(attempt=attempt_number, raw_output=response.content))
            return ExtractionResult(card=card, attempts=attempts)

        raise StructuredExtractionError(
            f"Failed to extract a valid JobCard for {posting_id}",
            job_posting_id=posting_id,
            prompt_version=prompt.prompt_id,
            attempts=max_attempts,
            last_errors=last_errors,
        )


def _validate_draft(content: str) -> JobCardDraft:
    payload = parse_json_object(content)
    return JobCardDraft.model_validate(payload)


def _format_validation_error(exc: Exception) -> str:
    if isinstance(exc, ValidationError):
        return exc.json()
    return str(exc)


def prompt_for(registry: PromptRegistry, prompt_version: str | None) -> PromptVersion:
    """Resolve a prompt version identifier against the registry."""
    return registry.get(prompt_version or DEFAULT_EXTRACTION_PROMPT_ID)


def _redact_card_fields(card: JobCard) -> JobCard:
    """Strip PII, secrets, and canaries from extracted free-text card fields."""
    return card.model_copy(
        update={
            "role_title": redact_pii(card.role_title) or card.role_title,
            "requirements": [redact_pii(item) for item in card.requirements],
            "responsibilities": [redact_pii(item) for item in card.responsibilities],
            "remote_regions": [redact_pii(item) for item in card.remote_regions],
            "tech_stack_required": [redact_pii(item) for item in card.tech_stack_required],
            "tech_stack_nice_to_have": [redact_pii(item) for item in card.tech_stack_nice_to_have],
        }
    )
