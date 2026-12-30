"""Telemetry repository protocol for LLM call records."""

from __future__ import annotations

from typing import Protocol

from job_engine.llm.models import LLMCallRecord, TelemetryListFilters


class TelemetryRepository(Protocol):
    """Async persistence API for the LLM telemetry ledger."""

    async def record(self, call: LLMCallRecord) -> LLMCallRecord:
        """Persist one successful or failed LLM call."""

    async def list_calls(self, filters: TelemetryListFilters | None = None) -> list[LLMCallRecord]:
        """Return recent call records matching optional filters."""

    async def list_all(self) -> list[LLMCallRecord]:
        """Return every stored call record for aggregation."""
