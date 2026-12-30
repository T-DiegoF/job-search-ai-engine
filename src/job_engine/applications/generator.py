"""Grounded application-package generator with citation and faithfulness checks."""

from __future__ import annotations

import json
from datetime import datetime
from uuid import uuid4

from pydantic import ValidationError

from job_engine.applications.errors import ApplicationGenerationError
from job_engine.applications.models import ApplicationPackage, ApplicationPackageDraft, CitedLine
from job_engine.domain.job_card import JobCard
from job_engine.domain.text import utcnow
from job_engine.evals.faithfulness import verify_draft_lines
from job_engine.extract.parser import parse_json_object
from job_engine.llm.client import InstrumentedLLMClient
from job_engine.llm.models import LLMRequest, SamplingConfig
from job_engine.logging import get_logger
from job_engine.prompts.application_generation import (
    APPLICATION_PROMPT_ID,
    render_application_payload,
)
from job_engine.prompts.registry import PromptRegistry
from job_engine.rag.models import ContextBundle, ExperienceKnowledgeBase
from job_engine.security.policy import default_policy_engine

logger = get_logger(__name__)


class ApplicationPackageGenerator:
    """Generate a cited ApplicationPackage through InstrumentedLLMClient."""

    def __init__(
        self,
        client: InstrumentedLLMClient,
        registry: PromptRegistry,
        kb: ExperienceKnowledgeBase,
        *,
        default_model: str,
        max_repair_retries: int = 2,
        now: datetime | None = None,
    ) -> None:
        self._client = client
        self._registry = registry
        self._kb = kb
        self._default_model = default_model
        self._max_repair_retries = max(0, max_repair_retries)
        self._now = now

    async def generate(
        self,
        card: JobCard,
        context: ContextBundle,
        *,
        company_name: str,
        prompt_version: str | None = None,
        model: str | None = None,
    ) -> ApplicationPackage:
        """Generate, validate, and ground one application package."""
        prompt = self._registry.get(prompt_version or APPLICATION_PROMPT_ID)
        model_name = model or self._default_model
        payload = render_application_payload(card, context, company_name=company_name)
        last_errors = ""
        previous_output = ""
        max_attempts = 1 + self._max_repair_retries

        for attempt_number in range(1, max_attempts + 1):
            messages = (
                prompt.render_messages(payload)
                if attempt_number == 1
                else prompt.render_repair_messages(
                    user_payload=payload,
                    previous_output=previous_output,
                    validation_errors=last_errors,
                )
            )
            response = await self._client.complete(
                LLMRequest(
                    model=model_name,
                    messages=messages,
                    sampling=SamplingConfig(temperature=0.0, max_tokens=2048),
                    task_name="application_generation",
                )
            )
            previous_output = response.content
            try:
                draft = _validate_draft(response.content)
                _assert_citations_allowed(draft, context)
                _assert_faithful(draft, self._kb)
            except (json.JSONDecodeError, ValidationError, ValueError) as exc:
                last_errors = _format_error(exc)
                logger.warning(
                    "application_generation_invalid",
                    job_posting_id=card.job_posting_id,
                    prompt_version=prompt.prompt_id,
                    attempt=attempt_number,
                    error=last_errors,
                )
                continue
            package = _to_package(
                draft,
                card=card,
                context=context,
                company_name=company_name,
                prompt_version=prompt.prompt_id,
                model_used=model_name,
                created_at=self._now or utcnow(),
            )
            decision = default_policy_engine().scan_application_package(package, self._kb)
            if decision.blocked:
                last_errors = decision.reason
                logger.warning(
                    "application_generation_blocked",
                    job_posting_id=card.job_posting_id,
                    reason=decision.reason,
                )
                continue
            return package

        raise ApplicationGenerationError(
            f"Failed to generate a faithful application package for {card.job_posting_id}",
            job_posting_id=card.job_posting_id,
            prompt_version=prompt.prompt_id,
            last_errors=last_errors,
        )


def _validate_draft(content: str) -> ApplicationPackageDraft:
    return ApplicationPackageDraft.model_validate(parse_json_object(content))


def _assert_citations_allowed(draft: ApplicationPackageDraft, context: ContextBundle) -> None:
    allowed = context.source_ids()
    for line in _draft_lines(draft):
        unknown = [citation for citation in line.citations if citation not in allowed]
        if unknown:
            joined = ", ".join(unknown)
            raise ValueError(f"citations must come from retrieved chunks: {joined}")


def _assert_faithful(draft: ApplicationPackageDraft, kb: ExperienceKnowledgeBase) -> None:
    report = verify_draft_lines(_draft_lines(draft), kb)
    if report.passed:
        return
    details = "; ".join(issue.detail for issue in report.issues)
    raise ValueError(f"faithfulness check failed: {details}")


def _draft_lines(draft: ApplicationPackageDraft) -> list[CitedLine]:
    lines = [
        *draft.cv_bullets,
        *draft.cover_letter_paragraphs,
        *draft.outreach_email.body_lines,
    ]
    lines.extend(item.answer for item in draft.faq_answers)
    return lines


def _to_package(
    draft: ApplicationPackageDraft,
    *,
    card: JobCard,
    context: ContextBundle,
    company_name: str,
    prompt_version: str,
    model_used: str,
    created_at: datetime,
) -> ApplicationPackage:
    payload = draft.model_dump()
    payload.update(
        {
            "application_id": str(uuid4()),
            "job_posting_id": card.job_posting_id,
            "company_name": company_name,
            "role_title": card.role_title,
            "status": "pending_review",
            "prompt_version": prompt_version,
            "model_used": model_used,
            "used_rag": context.used_rag,
            "context_tokens": context.context_tokens,
            "retrieved_chunks": [chunk.model_dump() for chunk in context.chunks],
            "human_note": None,
            "created_at": created_at,
            "decided_at": None,
        }
    )
    return ApplicationPackage.model_validate(payload)


def _format_error(exc: Exception) -> str:
    if isinstance(exc, ValidationError):
        return exc.json()
    return str(exc)
