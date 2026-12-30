"""Persistent human feedback loop and analytics for prompt and filter improvements."""

from __future__ import annotations

import uuid

from job_engine.db.feedback import FeedbackRepository
from job_engine.domain.text import utcnow
from job_engine.product.models import (
    FeedbackAnalytics,
    FeedbackCreateRequest,
    FeedbackRecord,
)

_SIGNAL_BY_REASON: dict[str, str] = {
    "wrong_english_level": (
        "Review English-level extraction and the hard-filter ceiling; "
        "reviewers marked English as wrong."
    ),
    "bad_stack_match": (
        "Review profile-fit rerank weights; reviewers marked the stack match as poor."
    ),
    "great_cv_bullets": (
        "Keep the current grounded CV prompt; reviewers marked the bullets as useful."
    ),
    "hallucination_caught": (
        "Tighten the faithfulness gate and citation coverage before auto-shortlist."
    ),
    "company_too_large": (
        "Review the company-size hard filter; reviewers marked the employer as too large."
    ),
    "other": "Inspect free-text notes for a new failure mode before changing prompts.",
}


class FeedbackService:
    """Record ratings and summarize them into actionable improvement signals."""

    def __init__(self, repository: FeedbackRepository) -> None:
        self._repository = repository

    async def record(self, payload: FeedbackCreateRequest) -> FeedbackRecord:
        """Persist one human rating. Feedback never sends an application."""
        record = FeedbackRecord(
            feedback_id=str(uuid.uuid4()),
            created_at=utcnow(),
            job_id=payload.job_id,
            application_id=payload.application_id,
            rating=payload.rating,
            reason_tag=payload.reason_tag,
            note=payload.note,
        )
        return await self._repository.insert(record)

    async def summarize(self, *, recent_limit: int = 20) -> FeedbackAnalytics:
        """Return approval rate, rejection reasons, and improvement signals."""
        rows = await self._repository.list_all()
        helpful = sum(1 for row in rows if row.rating == "helpful")
        not_helpful = sum(1 for row in rows if row.rating == "not_helpful")
        total = len(rows)
        reasons: dict[str, int] = {}
        for row in rows:
            if row.rating != "not_helpful":
                continue
            reasons[row.reason_tag] = reasons.get(row.reason_tag, 0) + 1
        signals = _signals(rows, reasons)
        rate = 0.0 if total == 0 else helpful / total
        recent = await self._repository.list_recent(limit=recent_limit)
        return FeedbackAnalytics(
            total=total,
            helpful_count=helpful,
            not_helpful_count=not_helpful,
            approval_rate=round(rate, 4),
            rejection_reasons=reasons,
            improvement_signals=signals,
            recent=recent,
        )


def _signals(rows: list[FeedbackRecord], reasons: dict[str, int]) -> list[str]:
    if not rows:
        return ["No human feedback recorded yet."]
    signals: list[str] = []
    for reason, _count in sorted(reasons.items(), key=lambda item: (-item[1], item[0])):
        signal = _SIGNAL_BY_REASON.get(reason)
        if signal and signal not in signals:
            signals.append(signal)
    helpful_great = any(
        row.rating == "helpful" and row.reason_tag == "great_cv_bullets" for row in rows
    )
    if helpful_great and _SIGNAL_BY_REASON["great_cv_bullets"] not in signals:
        signals.append(_SIGNAL_BY_REASON["great_cv_bullets"])
    if not signals:
        signals.append("Ratings are mixed; keep a human in the loop before changing prompts.")
    return signals
