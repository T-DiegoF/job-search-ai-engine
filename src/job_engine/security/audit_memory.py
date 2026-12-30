"""In-memory security audit store for tests and offline runs."""

from __future__ import annotations

from job_engine.security.models import SecurityAuditEvent


class InMemorySecurityAuditRepository:
    """Process-local audit log, newest events last until listed."""

    def __init__(self) -> None:
        self._events: list[SecurityAuditEvent] = []

    async def record(self, event: SecurityAuditEvent) -> SecurityAuditEvent:
        self._events.append(event)
        return event

    async def list_recent(self, *, limit: int = 50) -> list[SecurityAuditEvent]:
        capped = max(1, min(limit, 200))
        return list(reversed(self._events[-capped:]))
