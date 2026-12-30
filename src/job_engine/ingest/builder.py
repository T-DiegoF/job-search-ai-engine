"""Helpers to assemble normalized JobPosting instances."""

from __future__ import annotations

from datetime import datetime
from typing import Any

from job_engine.domain.hashing import compute_content_hash
from job_engine.domain.models import JobPosting
from job_engine.domain.normalize import (
    infer_company_size_max,
    infer_english_requirement,
    infer_remote_policy,
)
from job_engine.domain.text import html_to_text, utcnow


def build_job_posting(
    *,
    source: str,
    external_id: str,
    canonical_url: str,
    company_name: str,
    title: str,
    description_raw: str,
    location: str | None = None,
    workplace_type: str | None = None,
    company_size_max: int | None = None,
    salary_raw: str | None = None,
    posted_at: datetime | None = None,
    ingested_at: datetime | None = None,
    raw_metadata: dict[str, Any] | None = None,
) -> JobPosting:
    """Normalize inferred fields and compute a stable content hash."""
    description_text = html_to_text(description_raw) if description_raw else ""
    combined = f"{title}\n{location or ''}\n{description_text}"
    remote_policy = infer_remote_policy(
        location=location,
        workplace_type=workplace_type,
        description=description_text,
    )
    english_requirement = infer_english_requirement(combined)
    size = infer_company_size_max(combined, explicit=company_size_max)
    ingested = ingested_at or utcnow()
    content_hash = compute_content_hash(
        source=source,
        external_id=str(external_id),
        canonical_url=canonical_url,
        company_name=company_name,
        title=title,
        description_raw=description_raw,
        location=location,
        salary_raw=salary_raw,
        posted_at=posted_at,
    )
    return JobPosting(
        source=source,
        external_id=str(external_id),
        canonical_url=canonical_url,
        company_name=company_name,
        title=title,
        description_raw=description_raw,
        location=location,
        remote_policy=remote_policy,
        english_requirement=english_requirement,
        company_size_max=size,
        salary_raw=salary_raw,
        posted_at=posted_at,
        ingested_at=ingested,
        content_hash=content_hash,
        raw_metadata=raw_metadata or {},
    )
