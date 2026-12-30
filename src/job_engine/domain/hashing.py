"""Stable content hashing for change detection."""

from __future__ import annotations

import hashlib
from datetime import datetime

from job_engine.domain.models import JobPosting


def compute_content_hash(
    *,
    source: str,
    external_id: str,
    canonical_url: str,
    company_name: str,
    title: str,
    description_raw: str,
    location: str | None,
    salary_raw: str | None,
    posted_at: datetime | None,
) -> str:
    """Return a SHA-256 hex digest of the posting's business content."""
    posted = posted_at.isoformat() if posted_at is not None else ""
    payload = "\n".join(
        [
            source.strip(),
            external_id.strip(),
            canonical_url.strip(),
            company_name.strip(),
            title.strip(),
            description_raw.strip(),
            (location or "").strip(),
            (salary_raw or "").strip(),
            posted,
        ]
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def hash_job_posting(job: JobPosting) -> str:
    """Hash an existing posting using the canonical field set."""
    return compute_content_hash(
        source=job.source,
        external_id=job.external_id,
        canonical_url=job.canonical_url,
        company_name=job.company_name,
        title=job.title,
        description_raw=job.description_raw,
        location=job.location,
        salary_raw=job.salary_raw,
        posted_at=job.posted_at,
    )
