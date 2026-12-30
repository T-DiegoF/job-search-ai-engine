"""Postgres repository for generated application packages."""

from __future__ import annotations

import json
from datetime import datetime

import asyncpg

from job_engine.applications.models import ApplicationPackage, ApprovalStatus
from job_engine.domain.text import ensure_utc

_UPSERT_SQL = """
INSERT INTO application_packages (
    application_id, job_posting_id, status, human_note, payload, created_at, decided_at
) VALUES ($1, $2, $3, $4, $5::jsonb, $6, $7)
ON CONFLICT (application_id) DO UPDATE SET
    job_posting_id = EXCLUDED.job_posting_id,
    status = EXCLUDED.status,
    human_note = EXCLUDED.human_note,
    payload = EXCLUDED.payload,
    decided_at = EXCLUDED.decided_at
"""


class PostgresApplicationRepository:
    """Postgres-backed application packages with approval status."""

    def __init__(self, pool: asyncpg.Pool) -> None:
        self._pool = pool

    async def upsert(self, package: ApplicationPackage) -> ApplicationPackage:
        async with self._pool.acquire() as connection:
            await connection.execute(
                _UPSERT_SQL,
                package.application_id,
                package.job_posting_id,
                package.status,
                package.human_note,
                json.dumps(package.model_dump(mode="json")),
                package.created_at,
                package.decided_at,
            )
        return package

    async def get(self, application_id: str) -> ApplicationPackage | None:
        async with self._pool.acquire() as connection:
            row = await connection.fetchrow(
                "SELECT payload FROM application_packages WHERE application_id = $1",
                application_id,
            )
        return _row_to_package(row) if row is not None else None

    async def list_packages(
        self,
        *,
        status: ApprovalStatus | None = None,
        limit: int = 50,
    ) -> list[ApplicationPackage]:
        async with self._pool.acquire() as connection:
            if status is None:
                rows = await connection.fetch(
                    """
                    SELECT payload FROM application_packages
                    ORDER BY created_at DESC
                    LIMIT $1
                    """,
                    max(1, limit),
                )
            else:
                rows = await connection.fetch(
                    """
                    SELECT payload FROM application_packages
                    WHERE status = $1
                    ORDER BY created_at DESC
                    LIMIT $2
                    """,
                    status,
                    max(1, limit),
                )
        return [_row_to_package(row) for row in rows]


def _row_to_package(row: asyncpg.Record) -> ApplicationPackage:
    payload = row["payload"]
    if isinstance(payload, str):
        payload = json.loads(payload)
    data = dict(payload)
    for key in ("created_at", "decided_at"):
        value = data.get(key)
        if isinstance(value, str):
            data[key] = ensure_utc(datetime.fromisoformat(value))
    return ApplicationPackage.model_validate(data)
