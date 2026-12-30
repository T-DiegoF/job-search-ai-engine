"""In-memory human-feedback repository for tests and fixture runs."""

from __future__ import annotations

from job_engine.product.models import FeedbackRecord


class InMemoryFeedbackRepository:
    """Process-local store for structured human ratings."""

    def __init__(self) -> None:
        self._rows: dict[str, FeedbackRecord] = {}

    async def insert(self, record: FeedbackRecord) -> FeedbackRecord:
        self._rows[record.feedback_id] = record
        return record

    async def list_recent(self, *, limit: int = 50) -> list[FeedbackRecord]:
        rows = sorted(self._rows.values(), key=lambda item: item.created_at, reverse=True)
        return rows[: max(1, limit)]

    async def list_all(self) -> list[FeedbackRecord]:
        return sorted(self._rows.values(), key=lambda item: item.created_at, reverse=True)
