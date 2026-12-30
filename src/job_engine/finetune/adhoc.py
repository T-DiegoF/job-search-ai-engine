"""Build a normalized JobPosting from an ad-hoc classify request."""

from __future__ import annotations

from job_engine.domain.hashing import compute_content_hash
from job_engine.domain.models import EnglishRequirement, JobPosting, RemotePolicy
from job_engine.domain.text import utcnow

ADHOC_SOURCE = "manual"
ADHOC_URL_PREFIX = "https://example.com/jobs/"


def posting_from_text(
    *,
    title: str,
    description_raw: str,
    location: str | None = None,
    company_name: str = "Unknown",
    external_id: str = "adhoc",
) -> JobPosting:
    """Create a JobPosting suitable for local classifier inference."""
    ingested_at = utcnow()
    canonical_url = f"{ADHOC_URL_PREFIX}{external_id}"
    content_hash = compute_content_hash(
        source=ADHOC_SOURCE,
        external_id=external_id,
        canonical_url=canonical_url,
        company_name=company_name,
        title=title,
        description_raw=description_raw,
        location=location,
        salary_raw=None,
        posted_at=None,
    )
    return JobPosting(
        source=ADHOC_SOURCE,
        external_id=external_id,
        canonical_url=canonical_url,
        company_name=company_name,
        title=title,
        description_raw=description_raw,
        location=location,
        remote_policy=RemotePolicy.UNKNOWN,
        english_requirement=EnglishRequirement.UNKNOWN,
        ingested_at=ingested_at,
        content_hash=content_hash,
    )
