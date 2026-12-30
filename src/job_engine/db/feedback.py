"""Human-feedback repository protocol."""

from __future__ import annotations

from typing import Protocol

from job_engine.product.models import FeedbackRecord


class FeedbackRepository(Protocol):
    """Async persistence API for structured human ratings."""

    async def insert(self, record: FeedbackRecord) -> FeedbackRecord:
        """Store one feedback row."""

    async def list_recent(self, *, limit: int = 50) -> list[FeedbackRecord]:
        """Return newest feedback first."""

    async def list_all(self) -> list[FeedbackRecord]:
        """Return every stored feedback row."""
