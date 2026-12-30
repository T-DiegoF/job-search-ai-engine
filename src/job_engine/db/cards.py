"""Job-card repository protocol."""

from __future__ import annotations

from typing import Protocol

from job_engine.domain.job_card import JobCard


class JobCardRepository(Protocol):
    """Async persistence API for validated job cards."""

    async def upsert(self, card: JobCard) -> JobCard:
        """Insert or replace the card for `(job_posting_id, prompt_version)`."""

    async def get(
        self,
        job_posting_id: str,
        *,
        prompt_version: str | None = None,
    ) -> JobCard | None:
        """Return a card by posting id, optionally pinned to a prompt version."""

    async def list_for_posting(self, job_posting_id: str) -> list[JobCard]:
        """Return every stored prompt version for one posting."""
