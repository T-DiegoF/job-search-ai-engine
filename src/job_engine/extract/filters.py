"""Re-evaluate Module 0 hard filters using structured JobCard fields."""

from __future__ import annotations

from job_engine.domain.job_card import EnglishLevel, JobCard, WorkMode
from job_engine.domain.models import EnglishRequirement, FilterResult, JobPosting, RemotePolicy
from job_engine.filters.engine import HardFilterEngine

_ENGLISH_TO_REQUIREMENT: dict[EnglishLevel, EnglishRequirement] = {
    EnglishLevel.NONE: EnglishRequirement.NONE,
    EnglishLevel.BASIC: EnglishRequirement.BASIC,
    EnglishLevel.INTERMEDIATE_B1: EnglishRequirement.INTERMEDIATE,
    EnglishLevel.UPPER_INTERMEDIATE_B2: EnglishRequirement.UPPER_INTERMEDIATE,
    EnglishLevel.ADVANCED_C1_PLUS: EnglishRequirement.ADVANCED,
}

_WORK_MODE_TO_POLICY: dict[WorkMode, RemotePolicy] = {
    WorkMode.REMOTE: RemotePolicy.REMOTE,
    WorkMode.HYBRID: RemotePolicy.HYBRID,
    WorkMode.ONSITE: RemotePolicy.ONSITE,
}


def enrich_posting_with_card(job: JobPosting, card: JobCard) -> JobPosting:
    """Overlay extracted structured fields onto a posting without mutating storage."""
    updates: dict[str, object] = {}
    if card.english_level is not None:
        updates["english_requirement"] = _ENGLISH_TO_REQUIREMENT[card.english_level]
    if card.work_mode is not None:
        updates["remote_policy"] = _WORK_MODE_TO_POLICY[card.work_mode]
    if card.company_size_max_hint is not None:
        updates["company_size_max"] = card.company_size_max_hint
    if not updates:
        return job
    return job.model_copy(update=updates)


def evaluate_job_with_card(
    engine: HardFilterEngine,
    job: JobPosting,
    card: JobCard,
) -> FilterResult:
    """Run hard filters against the posting after applying JobCard enrichments."""
    return engine.evaluate(enrich_posting_with_card(job, card))
