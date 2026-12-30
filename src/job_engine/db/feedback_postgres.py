"""Postgres repository for structured human feedback."""

from __future__ import annotations

import asyncpg

from job_engine.domain.text import ensure_utc
from job_engine.product.models import FeedbackRecord

_INSERT_SQL = """
INSERT INTO product_feedback (
    feedback_id, created_at, job_id, application_id, rating, reason_tag, note
) VALUES ($1, $2, $3, $4, $5, $6, $7)
"""

_LIST_SQL = """
SELECT feedback_id, created_at, job_id, application_id, rating, reason_tag, note
FROM product_feedback
ORDER BY created_at DESC
"""


class PostgresFeedbackRepository:
    """Postgres-backed human feedback rows."""

    def __init__(self, pool: asyncpg.Pool) -> None:
        self._pool = pool

    async def insert(self, record: FeedbackRecord) -> FeedbackRecord:
        async with self._pool.acquire() as connection:
            await connection.execute(
                _INSERT_SQL,
                record.feedback_id,
                record.created_at,
                record.job_id,
                record.application_id,
                record.rating,
                record.reason_tag,
                record.note,
            )
        return record

    async def list_recent(self, *, limit: int = 50) -> list[FeedbackRecord]:
        rows = await self.list_all()
        return rows[: max(1, limit)]

    async def list_all(self) -> list[FeedbackRecord]:
        async with self._pool.acquire() as connection:
            fetched = await connection.fetch(_LIST_SQL)
        return [_row_to_record(row) for row in fetched]


def _row_to_record(row: asyncpg.Record) -> FeedbackRecord:
    return FeedbackRecord(
        feedback_id=row["feedback_id"],
        created_at=ensure_utc(row["created_at"]),
        job_id=row["job_id"],
        application_id=row["application_id"],
        rating=row["rating"],
        reason_tag=row["reason_tag"],
        note=row["note"],
    )
