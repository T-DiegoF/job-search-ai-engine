"""Validated application-package models with mandatory citations."""

from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from job_engine.rag.models import RetrievedChunk

ApprovalStatus = Literal["pending_review", "approved", "rejected"]
ApprovalDecision = Literal["approve", "reject"]


class CitedLine(BaseModel):
    """One generated line that must cite at least one experience source."""

    model_config = ConfigDict(extra="forbid")

    text: str
    citations: list[str] = Field(min_length=1)

    @field_validator("text")
    @classmethod
    def require_text(cls, value: str) -> str:
        text = value.strip()
        if not text:
            raise ValueError("cited line text must not be empty")
        return text

    @field_validator("citations")
    @classmethod
    def require_citations(cls, value: list[str]) -> list[str]:
        cleaned: list[str] = []
        seen: set[str] = set()
        for item in value:
            citation = item.strip()
            if not citation or citation in seen:
                continue
            seen.add(citation)
            cleaned.append(citation)
        if not cleaned:
            raise ValueError("every generated line must cite at least one source_id")
        return cleaned


class CitedQA(BaseModel):
    """FAQ answer with citations on the generated response."""

    model_config = ConfigDict(extra="forbid")

    question: str
    answer: CitedLine

    @field_validator("question")
    @classmethod
    def require_question(cls, value: str) -> str:
        text = value.strip()
        if not text:
            raise ValueError("FAQ question must not be empty")
        return text


class OutreachEmail(BaseModel):
    """Ready-to-copy outreach email. The system never sends it."""

    model_config = ConfigDict(extra="forbid")

    subject: str
    body_lines: list[CitedLine] = Field(min_length=1)

    @field_validator("subject")
    @classmethod
    def require_subject(cls, value: str) -> str:
        text = value.strip()
        if not text:
            raise ValueError("outreach email subject must not be empty")
        return text


class ApplicationPackageDraft(BaseModel):
    """LLM-produced application content. Every line must carry citations."""

    model_config = ConfigDict(extra="forbid")

    cv_bullets: list[CitedLine] = Field(min_length=1)
    cover_letter_paragraphs: list[CitedLine] = Field(min_length=1)
    outreach_email: OutreachEmail
    faq_answers: list[CitedQA] = Field(min_length=1)


class ApplicationPackage(ApplicationPackageDraft):
    """Persisted application package awaiting or recording a human decision."""

    application_id: str
    job_posting_id: str
    company_name: str
    role_title: str
    status: ApprovalStatus = "pending_review"
    prompt_version: str
    model_used: str
    used_rag: bool
    context_tokens: int = Field(ge=0)
    retrieved_chunks: list[RetrievedChunk] = Field(default_factory=list)
    human_note: str | None = None
    created_at: datetime
    decided_at: datetime | None = None

    @field_validator("application_id", "job_posting_id", "prompt_version", "model_used")
    @classmethod
    def require_metadata(cls, value: str) -> str:
        text = value.strip()
        if not text:
            raise ValueError("application metadata fields must not be empty")
        return text

    def cited_lines(self) -> list[CitedLine]:
        """Return every generated line that must pass the faithfulness gate."""
        lines = [
            *self.cv_bullets,
            *self.cover_letter_paragraphs,
            *self.outreach_email.body_lines,
        ]
        lines.extend(item.answer for item in self.faq_answers)
        return lines


class ApplicationListResponse(BaseModel):
    """API payload listing stored application packages."""

    model_config = ConfigDict(extra="forbid")

    total_returned: int
    applications: list[ApplicationPackage]


class ApplicationDecisionRequest(BaseModel):
    """Human approval payload. Approval never sends the application."""

    model_config = ConfigDict(extra="forbid")

    decision: ApprovalDecision
    note: str | None = None


def application_package_draft_json_schema() -> dict[str, object]:
    """Return the JSON Schema the generator asks the model to satisfy."""
    return ApplicationPackageDraft.model_json_schema()
