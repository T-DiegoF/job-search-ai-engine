"""Typed records for confidence, human feedback, and the fictional demo."""

from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

ConfidenceLevel = Literal["high", "medium", "low"]
RecommendedAction = Literal["auto_shortlist", "human_review", "escalate_frontier", "reject"]
FeedbackRating = Literal["helpful", "not_helpful"]
FeedbackReason = Literal[
    "wrong_english_level",
    "bad_stack_match",
    "great_cv_bullets",
    "hallucination_caught",
    "company_too_large",
    "other",
]

DEMO_LABEL = "FICTIONAL DEMO DATA"
FEEDBACK_REASONS: tuple[FeedbackReason, ...] = (
    "wrong_english_level",
    "bad_stack_match",
    "great_cv_bullets",
    "hallucination_caught",
    "company_too_large",
    "other",
)


class ConfidenceAssessment(BaseModel):
    """Calibrated uncertainty for one posting after filters, extraction, and grounding."""

    model_config = ConfigDict(extra="forbid")

    job_id: str
    level: ConfidenceLevel
    score: float = Field(ge=0.0, le=1.0)
    reasons: list[str] = Field(default_factory=list)
    recommended_action: RecommendedAction
    passed_filters: bool
    extraction_completeness: float = Field(ge=0.0, le=1.0)
    classifier_confidence: float | None = Field(default=None, ge=0.0, le=1.0)
    citation_coverage: float | None = Field(default=None, ge=0.0, le=1.0)
    security_finding_count: int = Field(ge=0)


class FeedbackCreateRequest(BaseModel):
    """Human rating captured from the review UI. Nothing is sent."""

    model_config = ConfigDict(extra="forbid")

    job_id: str | None = None
    application_id: str | None = None
    rating: FeedbackRating
    reason_tag: FeedbackReason
    note: str | None = None

    @field_validator("job_id", "application_id", "note")
    @classmethod
    def empty_to_none(cls, value: str | None) -> str | None:
        if value is None:
            return None
        text = value.strip()
        return text or None

    @model_validator(mode="after")
    def require_target(self) -> FeedbackCreateRequest:
        if self.job_id is None and self.application_id is None:
            raise ValueError("job_id or application_id is required")
        return self


class FeedbackRecord(BaseModel):
    """Persisted human feedback row."""

    model_config = ConfigDict(extra="forbid")

    feedback_id: str
    created_at: datetime
    job_id: str | None = None
    application_id: str | None = None
    rating: FeedbackRating
    reason_tag: FeedbackReason
    note: str | None = None


class FeedbackAnalytics(BaseModel):
    """Aggregated human ratings and the improvement signals they imply."""

    model_config = ConfigDict(extra="forbid")

    total: int = Field(ge=0)
    helpful_count: int = Field(ge=0)
    not_helpful_count: int = Field(ge=0)
    approval_rate: float = Field(ge=0.0, le=1.0)
    rejection_reasons: dict[str, int] = Field(default_factory=dict)
    improvement_signals: list[str] = Field(default_factory=list)
    recent: list[FeedbackRecord] = Field(default_factory=list)


class DemoJobPreview(BaseModel):
    """One ranked fictional posting shown in the demo summary."""

    model_config = ConfigDict(extra="forbid")

    job_id: str
    title: str
    company_name: str
    rank: int = Field(ge=1)
    hybrid_score: float
    passed_filters: bool
    fit_reasons: list[str] = Field(default_factory=list)
    gap_reasons: list[str] = Field(default_factory=list)
    confidence: ConfidenceAssessment


class DemoSummary(BaseModel):
    """End-to-end offline showcase over clearly labeled fictional data."""

    model_config = ConfigDict(extra="forbid")

    label: str = DEMO_LABEL
    jobs_ingested: int = Field(ge=0)
    jobs_passed_filters: int = Field(ge=0)
    jobs_rejected_filters: int = Field(ge=0)
    cards_extracted: int = Field(ge=0)
    ranked_jobs: list[DemoJobPreview] = Field(default_factory=list)
    companies_researched: list[str] = Field(default_factory=list)
    applications_drafted: int = Field(ge=0)
    pending_review: int = Field(ge=0)
    sent: bool = False
    redteam_attacks_blocked: int = Field(ge=0)
    redteam_gate_passed: bool
    soak_days_succeeded: int = Field(ge=0)
    soak_cost_per_application_usd: str
    finetune_cascade_accuracy: float = Field(ge=0.0, le=1.0)
    finetune_classifier_size: str
    next_steps: list[str] = Field(default_factory=list)
