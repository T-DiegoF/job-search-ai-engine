"""In-memory alert store for tests, soak runs, and offline API mode."""

from __future__ import annotations

from job_engine.ops.models import OpsAlert


class InMemoryAlertRepository:
    """Process-local alert history."""

    def __init__(self) -> None:
        self._alerts: list[OpsAlert] = []

    async def record(self, alert: OpsAlert) -> OpsAlert:
        self._alerts.append(alert)
        return alert

    async def list_alerts(self, *, limit: int = 100) -> list[OpsAlert]:
        capped = max(1, min(limit, 500))
        return list(reversed(self._alerts[-capped:]))
