"""Security audit repository protocol."""

from __future__ import annotations

from typing import Protocol

from job_engine.security.models import SecurityAuditEvent


class SecurityAuditRepository(Protocol):
    """Persistence for security findings and blocked events."""

    async def record(self, event: SecurityAuditEvent) -> SecurityAuditEvent:
        """Store one audit event."""

    async def list_recent(self, *, limit: int = 50) -> list[SecurityAuditEvent]:
        """Return newest events first."""
