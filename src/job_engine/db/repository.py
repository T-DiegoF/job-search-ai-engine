"""Repository protocol shared by in-memory and Postgres implementations."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol

from pydantic import BaseModel, ConfigDict, Field

from job_engine.domain.models import JobPosting, UpsertResult


class JobListFilters(BaseModel):
    """Query filters for listing stored postings."""

    model_config = ConfigDict(extra="forbid")

    source: str | None = None
    remote_policy: str | None = None
    company_name: str | None = None
    query: str | None = None
    limit: int = Field(default=50, ge=1, le=500)
    offset: int = Field(default=0, ge=0)


class JobRepository(Protocol):
    """Async persistence API with idempotent upserts."""

    async def upsert_many(self, jobs: Sequence[JobPosting]) -> UpsertResult:
        """Insert new postings and update changed ones without creating duplicates."""

    async def list_jobs(self, filters: JobListFilters | None = None) -> list[JobPosting]:
        """Return stored postings matching optional filters."""

    async def count(self) -> int:
        """Return the number of stored postings."""

    async def get_by_key(self, source: str, external_id: str) -> JobPosting | None:
        """Fetch a posting by its uniqueness key."""

    async def get_by_public_id(self, job_posting_id: str) -> JobPosting | None:
        """Fetch a posting by the public `<source>:<external_id>` identifier."""
