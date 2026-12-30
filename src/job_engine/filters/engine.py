"""Deterministic hard filters that run before any LLM call."""

from __future__ import annotations

from datetime import datetime, timedelta

from job_engine.config import Settings
from job_engine.domain.models import (
    ENGLISH_RANK,
    CandidateFilterProfile,
    EnglishRequirement,
    FilterResult,
    JobPosting,
    RemotePolicy,
)
from job_engine.domain.normalize import infer_english_requirement, infer_remote_policy
from job_engine.domain.text import html_to_text, normalize_for_match, utcnow

_LATAM_AND_OPEN_REGIONS = [
    "argentina",
    "latam",
    "latin america",
    "latinoamerica",
    "south america",
    "sudamerica",
    "worldwide",
    "anywhere",
    "global",
    "americas",
    "brazil",
    "brasil",
    "chile",
    "colombia",
    "mexico",
    "peru",
    "uruguay",
    "paraguay",
    "bolivia",
    "ecuador",
    "remote",
    "remoto",
]

_LOCKED_REGION_MARKERS = [
    "united states",
    "usa",
    "u.s.",
    "u.s.a",
    "us only",
    "canada",
    "united kingdom",
    "uk only",
    "netherlands",
    "germany",
    "france",
    "spain",
    "portugal",
    "ireland",
    "poland",
    "europe",
    "european union",
    "emea",
    "eu only",
]

_RESIDENCY_PATTERNS = [
    "must be located in",
    "must be based in",
    "must reside in",
    "must live in",
    "must be authorized to work in",
    "authorized to work in the united states",
    "authorized to work in the us",
    "us work authorization",
    "eu work permit",
    "right to work in the uk",
    "candidates must be in",
    "only accepting candidates in",
    "residency required",
]


def default_profile(settings: Settings | None = None) -> CandidateFilterProfile:
    """Build the owner's default search profile from settings."""
    settings = settings or Settings()
    return CandidateFilterProfile(
        max_company_size=settings.max_company_size,
        max_posting_age_days=settings.max_posting_age_days,
        require_remote=settings.require_remote,
    )


class HardFilterEngine:
    """Apply auditable, deterministic rejection rules to a normalized posting."""

    def __init__(
        self,
        profile: CandidateFilterProfile | None = None,
        *,
        now: datetime | None = None,
    ) -> None:
        self.profile = profile or CandidateFilterProfile()
        self.now = now or utcnow()

    def evaluate(self, job: JobPosting) -> FilterResult:
        reasons: list[str] = []
        reasons.extend(self._english_reasons(job))
        reasons.extend(self._remote_reasons(job))
        reasons.extend(self._company_size_reasons(job))
        reasons.extend(self._freshness_reasons(job))
        return FilterResult(passed=not reasons, rejection_reasons=reasons)

    def _combined_text(self, job: JobPosting) -> str:
        return f"{job.title}\n{job.location or ''}\n{html_to_text(job.description_raw)}"

    def _english_reasons(self, job: JobPosting) -> list[str]:
        requirement = job.english_requirement
        if requirement is EnglishRequirement.UNKNOWN:
            requirement = infer_english_requirement(self._combined_text(job))
        if requirement is EnglishRequirement.UNKNOWN:
            if self.profile.reject_unspecified_english:
                return ["english_requirement_unspecified"]
            return []
        if requirement is EnglishRequirement.NONE:
            return []
        required_rank = ENGLISH_RANK[requirement]
        allowed_rank = ENGLISH_RANK[self.profile.max_english]
        if required_rank > allowed_rank:
            return [f"english_requirement_too_high:{requirement.value}"]
        return []

    def _remote_reasons(self, job: JobPosting) -> list[str]:
        if not self.profile.require_remote:
            return []
        policy = job.remote_policy
        if policy is RemotePolicy.UNKNOWN:
            policy = infer_remote_policy(
                location=job.location,
                workplace_type=None,
                description=job.description_raw,
            )
        reasons: list[str] = []
        if policy is RemotePolicy.HYBRID:
            reasons.append("workplace_hybrid")
        elif policy is RemotePolicy.ONSITE:
            reasons.append("workplace_onsite")
        elif policy is RemotePolicy.UNKNOWN:
            reasons.append("remote_eligibility_unknown")

        blob = normalize_for_match(self._combined_text(job))
        location = normalize_for_match(job.location or "")
        if self._is_residency_locked(blob, location):
            reasons.append("residency_locked_outside_latam")
        return reasons

    def _is_residency_locked(self, blob: str, location: str) -> bool:
        allowed = [normalize_for_match(region) for region in self.profile.allowed_remote_regions]
        allowed.extend(_LATAM_AND_OPEN_REGIONS)
        location_allows = any(
            region in location for region in allowed if region not in {"remote", "remoto"}
        )
        text_allows = any(
            region in blob for region in allowed if region not in {"remote", "remoto"}
        )
        locked_in_location = any(marker in location for marker in _LOCKED_REGION_MARKERS)
        locked_in_text = any(pattern in blob for pattern in _RESIDENCY_PATTERNS)
        if locked_in_text and not (location_allows or text_allows):
            return True
        if locked_in_location and not location_allows:
            return True
        # "Remote, Netherlands" is remote but geographically locked.
        remote_locked = "remote" in location or "remoto" in location
        return locked_in_location and remote_locked and not location_allows

    def _company_size_reasons(self, job: JobPosting) -> list[str]:
        limit = self.profile.max_company_size
        if limit is None or job.company_size_max is None:
            return []
        if job.company_size_max > limit:
            return [f"company_size_exceeds_limit:{job.company_size_max}>{limit}"]
        return []

    def _freshness_reasons(self, job: JobPosting) -> list[str]:
        max_age = self.profile.max_posting_age_days
        if max_age is None or job.posted_at is None:
            return []
        age = self.now - job.posted_at
        if age > timedelta(days=max_age):
            return [f"posting_older_than_{max_age}_days"]
        return []
