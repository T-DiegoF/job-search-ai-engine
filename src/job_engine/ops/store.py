"""Alert persistence protocol."""

from __future__ import annotations

from typing import Protocol

from job_engine.ops.models import OpsAlert


class AlertRepository(Protocol):
    """Persistence for SLO alerts."""

    async def record(self, alert: OpsAlert) -> OpsAlert:
        """Store one alert."""

    async def list_alerts(self, *, limit: int = 100) -> list[OpsAlert]:
        """Return newest alerts first."""
