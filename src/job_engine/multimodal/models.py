"""Pydantic models for vision calls and multimodal ingest results."""

from __future__ import annotations

from decimal import Decimal
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from job_engine.domain.job_card import JobCard
from job_engine.domain.models import FilterResult, JobPosting

VisionDetail = Literal["low", "high"]
ExtractionMode = Literal["pdf_text", "vision_ocr"]
MediaKind = Literal["pdf", "png", "jpeg", "webp"]


class VisionRequest(BaseModel):
    """One document or image submitted to a vision provider."""

    model_config = ConfigDict(extra="forbid")

    media_bytes: bytes
    mime_type: str
    filename: str
    detail: VisionDetail = "low"
    prompt: str = "Extract the job posting text exactly as written. Do not invent fields."
    width: int | None = Field(default=None, ge=1)
    height: int | None = Field(default=None, ge=1)


class VisionResult(BaseModel):
    """Extracted text plus token, cost, and latency accounting."""

    model_config = ConfigDict(extra="forbid")

    text: str
    provider: str
    model: str
    detail: VisionDetail
    prompt_tokens: int = Field(ge=0)
    completion_tokens: int = Field(ge=0)
    estimated_cost_usd: Decimal
    latency_ms: float = Field(ge=0)
    extraction_mode: ExtractionMode = "vision_ocr"


class ParsedPostingFields(BaseModel):
    """Labeled fields recovered from extracted posting text."""

    model_config = ConfigDict(extra="forbid")

    company_name: str
    title: str
    location: str | None = None
    salary_raw: str | None = None
    canonical_url: str
    description_raw: str


class MultimodalIngestResult(BaseModel):
    """Normalized posting after multimodal ingest, hard filters, and extraction."""

    model_config = ConfigDict(extra="forbid")

    job: JobPosting
    job_posting_id: str
    extraction_mode: ExtractionMode
    media_kind: MediaKind
    filename: str
    vision_detail: VisionDetail | None = None
    vision_tokens: int = Field(default=0, ge=0)
    estimated_cost_usd: Decimal = Decimal("0")
    latency_ms: float = Field(default=0.0, ge=0)
    filter_result: FilterResult
    card: JobCard | None = None
    upsert_inserted: int = 0
    upsert_updated: int = 0
    upsert_skipped: int = 0
