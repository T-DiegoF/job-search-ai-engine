"""Postgres security audit store."""

from __future__ import annotations

import json

import asyncpg

from job_engine.security.models import SecurityAuditEvent

_INSERT_SQL = """
INSERT INTO security_audit_events (
    event_id, created_at, action, blocked, category, detail, job_posting_id, findings
) VALUES ($1, $2, $3, $4, $5, $6, $7, $8::jsonb)
"""
_LIST_SQL = """
SELECT event_id, created_at, action, blocked, category, detail, job_posting_id, findings
FROM security_audit_events
ORDER BY created_at DESC
LIMIT $1
"""


class PostgresSecurityAuditRepository:
    """Postgres-backed security audit events."""

    def __init__(self, pool: asyncpg.Pool) -> None:
        self._pool = pool

    async def record(self, event: SecurityAuditEvent) -> SecurityAuditEvent:
        async with self._pool.acquire() as connection:
            await connection.execute(
                _INSERT_SQL,
                event.event_id,
                event.created_at,
                event.action,
                event.blocked,
                event.category,
                event.detail,
                event.job_posting_id,
                json.dumps([finding.model_dump(mode="json") for finding in event.findings]),
            )
        return event

    async def list_recent(self, *, limit: int = 50) -> list[SecurityAuditEvent]:
        capped = max(1, min(limit, 200))
        async with self._pool.acquire() as connection:
            rows = await connection.fetch(_LIST_SQL, capped)
        events: list[SecurityAuditEvent] = []
        for row in rows:
            payload = dict(row)
            findings = payload.get("findings")
            if isinstance(findings, str):
                payload["findings"] = json.loads(findings)
            events.append(SecurityAuditEvent.model_validate(payload))
        return events
