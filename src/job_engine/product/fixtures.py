"""Clearly labeled fictional postings used by the 60-second demo."""

from __future__ import annotations

from datetime import UTC, datetime

from job_engine.domain.hashing import compute_content_hash
from job_engine.domain.models import EnglishRequirement, JobPosting, RemotePolicy
from job_engine.product.models import DEMO_LABEL

_POSTED = datetime(2026, 12, 20, 12, 0, tzinfo=UTC)
_INGESTED = datetime(2026, 12, 30, 12, 0, tzinfo=UTC)
_SUFFIX = f" {DEMO_LABEL}. This posting is synthetic and exists only for the offline demo."


def demo_postings() -> list[JobPosting]:
    """Return the fictional demo corpus. Every row is labeled as synthetic."""
    return [
        _posting(
            external_id="andes-backend",
            company_name="Andes Labs",
            title="Senior Backend Engineer",
            location="Remote, LATAM",
            remote_policy=RemotePolicy.REMOTE,
            english_requirement=EnglishRequirement.INTERMEDIATE,
            company_size_max=80,
            salary_raw="USD 4000-5500 monthly",
            description=(
                "Senior Backend Engineer. Fully remote from LATAM. Intermediate English (B1) "
                "required. Python, FastAPI and Postgres required. Docker is a plus. 4+ years "
                "of experience. Team of 80 employees. Build APIs."
                f"{_SUFFIX}"
            ),
        ),
        _posting(
            external_id="pampas-python",
            company_name="Pampas Soft",
            title="Python Backend Developer",
            location="Remote, Argentina",
            remote_policy=RemotePolicy.REMOTE,
            english_requirement=EnglishRequirement.INTERMEDIATE,
            company_size_max=40,
            salary_raw="USD 2800-3600 monthly",
            description=(
                "Python Backend Developer. 100% remote from Argentina. Intermediate English (B1). "
                "Python and Django required. PostgreSQL is a plus. 3+ years of experience. "
                "Company of 40 employees. Salary USD 2800-3600 monthly."
                f"{_SUFFIX}"
            ),
        ),
        _posting(
            external_id="andes-incomplete",
            company_name="Andes Labs",
            title="Backend Engineer",
            location="Remote, LATAM",
            remote_policy=RemotePolicy.REMOTE,
            english_requirement=EnglishRequirement.UNKNOWN,
            company_size_max=None,
            salary_raw=None,
            description=(
                "Backend Engineer. Remote LATAM. The posting does not state English level, "
                "salary, seniority, or years of experience. Stack mentions Python."
                f"{_SUFFIX}"
            ),
        ),
        _posting(
            external_id="northstar-staff",
            company_name="Northstar Cloud",
            title="Staff Backend Engineer",
            location="Remote, United States",
            remote_policy=RemotePolicy.REMOTE,
            english_requirement=EnglishRequirement.FLUENT,
            company_size_max=800,
            salary_raw="USD 180000-210000 annual",
            description=(
                "Staff Backend Engineer. Must be located in the United States. Fluent English "
                "required. 800 employees. Kubernetes and Go. Salary USD 180000-210000 annual."
                f"{_SUFFIX}"
            ),
        ),
        _posting(
            external_id="pampas-frontend",
            company_name="Pampas Soft",
            title="Frontend React Engineer",
            location="Remote, LATAM",
            remote_policy=RemotePolicy.REMOTE,
            english_requirement=EnglishRequirement.INTERMEDIATE,
            company_size_max=40,
            salary_raw=None,
            description=(
                "Frontend React Engineer. Remote LATAM. Intermediate English. 40 employees. "
                "React and TypeScript required. This is not a backend role."
                f"{_SUFFIX}"
            ),
        ),
    ]


def _posting(
    *,
    external_id: str,
    company_name: str,
    title: str,
    location: str,
    remote_policy: RemotePolicy,
    english_requirement: EnglishRequirement,
    company_size_max: int | None,
    salary_raw: str | None,
    description: str,
) -> JobPosting:
    source = "demo"
    canonical_url = f"https://demo.example/jobs/{external_id}"
    content_hash = compute_content_hash(
        source=source,
        external_id=external_id,
        canonical_url=canonical_url,
        company_name=company_name,
        title=title,
        description_raw=description,
        location=location,
        salary_raw=salary_raw,
        posted_at=_POSTED,
    )
    return JobPosting(
        source=source,
        external_id=external_id,
        canonical_url=canonical_url,
        company_name=company_name,
        title=title,
        description_raw=description,
        location=location,
        remote_policy=remote_policy,
        english_requirement=english_requirement,
        company_size_max=company_size_max,
        salary_raw=salary_raw,
        posted_at=_POSTED,
        ingested_at=_INGESTED,
        content_hash=content_hash,
        raw_metadata={"demo_label": DEMO_LABEL, "fictional": True},
    )
