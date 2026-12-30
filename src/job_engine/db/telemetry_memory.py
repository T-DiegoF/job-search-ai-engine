"""In-memory telemetry ledger used by tests, the API default, and offline benchmarks."""

from __future__ import annotations

from datetime import UTC, datetime

from job_engine.llm.models import LLMCallRecord, TelemetryListFilters


class InMemoryTelemetryRepository:
    """Process-local ledger with the same filter semantics as Postgres."""

    def __init__(self) -> None:
        self._calls: list[LLMCallRecord] = []

    async def record(self, call: LLMCallRecord) -> LLMCallRecord:
        stored = call
        if stored.created_at is None:
            stored = call.model_copy(update={"created_at": datetime.now(UTC).isoformat()})
        self._calls.append(stored)
        return stored

    async def list_calls(self, filters: TelemetryListFilters | None = None) -> list[LLMCallRecord]:
        filters = filters or TelemetryListFilters()
        rows = list(reversed(self._calls))
        if filters.model:
            rows = [row for row in rows if row.model == filters.model]
        if filters.task_name:
            rows = [row for row in rows if row.task_name == filters.task_name]
        if filters.status:
            rows = [row for row in rows if row.status == filters.status]
        return rows[: filters.limit]

    async def list_all(self) -> list[LLMCallRecord]:
        return list(self._calls)
