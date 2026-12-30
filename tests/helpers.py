"""Test helpers for building JobPosting instances."""

from __future__ import annotations

from datetime import UTC, datetime

from job_engine.domain.hashing import compute_content_hash
from job_engine.domain.models import EnglishRequirement, JobPosting, RemotePolicy

FROZEN_NOW = datetime(2026, 12, 30, 12, 0, tzinfo=UTC)


def make_job(**overrides: object) -> JobPosting:
    payload: dict[str, object] = {
        "source": "greenhouse",
        "external_id": "job-1",
        "canonical_url": "https://example.com/jobs/1",
        "company_name": "Example Co",
        "title": "Backend Engineer",
        "description_raw": "Remote LATAM role. Intermediate English. 50 employees.",
        "location": "Remote, LATAM",
        "remote_policy": RemotePolicy.REMOTE,
        "english_requirement": EnglishRequirement.INTERMEDIATE,
        "company_size_max": 50,
        "salary_raw": None,
        "posted_at": datetime(2026, 12, 20, tzinfo=UTC),
        "ingested_at": FROZEN_NOW,
        "raw_metadata": {},
    }
    payload.update(overrides)
    content_hash = compute_content_hash(
        source=str(payload["source"]),
        external_id=str(payload["external_id"]),
        canonical_url=str(payload["canonical_url"]),
        company_name=str(payload["company_name"]),
        title=str(payload["title"]),
        description_raw=str(payload["description_raw"]),
        location=payload["location"] if isinstance(payload["location"], str) else None,
        salary_raw=payload["salary_raw"] if isinstance(payload["salary_raw"], str) else None,
        posted_at=payload["posted_at"] if isinstance(payload["posted_at"], datetime) else None,
    )
    payload["content_hash"] = content_hash
    return JobPosting.model_validate(payload)
