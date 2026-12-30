"""In-memory repository used by tests and fixture dry-runs."""

from __future__ import annotations

from collections.abc import Sequence

from job_engine.db.repository import JobListFilters
from job_engine.domain.job_card import split_job_posting_id
from job_engine.domain.models import JobPosting, UpsertResult


class InMemoryJobRepository:
    """Process-local store with the same idempotent upsert semantics as Postgres."""

    def __init__(self) -> None:
        self._jobs: dict[tuple[str, str], JobPosting] = {}

    async def upsert_many(self, jobs: Sequence[JobPosting]) -> UpsertResult:
        result = UpsertResult()
        for job in jobs:
            key = job.dedupe_key
            existing = self._jobs.get(key)
            if existing is None:
                self._jobs[key] = job
                result.inserted += 1
            elif existing.content_hash != job.content_hash:
                self._jobs[key] = job
                result.updated += 1
            else:
                result.skipped += 1
        return result

    async def list_jobs(self, filters: JobListFilters | None = None) -> list[JobPosting]:
        filters = filters or JobListFilters()
        jobs = list(self._jobs.values())
        if filters.source:
            jobs = [job for job in jobs if job.source == filters.source]
        if filters.remote_policy:
            jobs = [job for job in jobs if job.remote_policy.value == filters.remote_policy]
        if filters.company_name:
            needle = filters.company_name.lower()
            jobs = [job for job in jobs if needle in job.company_name.lower()]
        if filters.query:
            needle = filters.query.lower()
            jobs = [
                job
                for job in jobs
                if needle in job.title.lower()
                or needle in job.company_name.lower()
                or needle in job.description_raw.lower()
            ]
        jobs.sort(key=lambda job: (job.posted_at is None, job.posted_at), reverse=True)
        return jobs[filters.offset : filters.offset + filters.limit]

    async def count(self) -> int:
        return len(self._jobs)

    async def get_by_key(self, source: str, external_id: str) -> JobPosting | None:
        return self._jobs.get((source, external_id))

    async def get_by_public_id(self, job_posting_id: str) -> JobPosting | None:
        try:
            source, external_id = split_job_posting_id(job_posting_id)
        except ValueError:
            return None
        return await self.get_by_key(source, external_id)

    def snapshot_keys(self) -> set[tuple[str, str]]:
        """Return uniqueness keys currently stored. Test helper."""
        return set(self._jobs)
