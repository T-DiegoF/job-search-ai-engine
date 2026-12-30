"""Connector protocol for public job sources."""

from __future__ import annotations

from typing import Protocol

from job_engine.domain.models import JobPosting


class ConnectorFetchError(Exception):
    """Raised when a connector cannot complete a fetch."""

    def __init__(self, source: str, message: str) -> None:
        super().__init__(message)
        self.source = source
        self.message = message


class JobConnector(Protocol):
    """Async source adapter that returns normalized job postings."""

    source: str

    async def fetch(self) -> list[JobPosting]:
        """Fetch and normalize postings from the source."""
