"""Postgres alert store backed by migration 011_production_ops.sql."""

from __future__ import annotations

import asyncpg

from job_engine.ops.models import OpsAlert

_INSERT_SQL = """
INSERT INTO ops_alerts (
    alert_id, rule_id, severity, status, message, observed_value, threshold, created_at
) VALUES ($1, $2, $3, $4, $5, $6, $7, $8)
"""
_LIST_SQL = """
SELECT alert_id, rule_id, severity, status, message, observed_value, threshold, created_at
FROM ops_alerts
ORDER BY created_at DESC
LIMIT $1
"""


class PostgresAlertRepository:
    """Postgres-backed SLO alerts."""

    def __init__(self, pool: asyncpg.Pool) -> None:
        self._pool = pool

    async def record(self, alert: OpsAlert) -> OpsAlert:
        async with self._pool.acquire() as connection:
            await connection.execute(
                _INSERT_SQL,
                alert.alert_id,
                alert.rule_id,
                alert.severity,
                alert.status,
                alert.message,
                alert.observed_value,
                alert.threshold,
                alert.created_at,
            )
        return alert

    async def list_alerts(self, *, limit: int = 100) -> list[OpsAlert]:
        capped = max(1, min(limit, 500))
        async with self._pool.acquire() as connection:
            rows = await connection.fetch(_LIST_SQL, capped)
        alerts: list[OpsAlert] = []
        for row in rows:
            payload = dict(row)
            created = payload.get("created_at")
            isoformat = getattr(created, "isoformat", None)
            if callable(isoformat):
                payload["created_at"] = str(isoformat())
            alerts.append(OpsAlert.model_validate(payload))
        return alerts
