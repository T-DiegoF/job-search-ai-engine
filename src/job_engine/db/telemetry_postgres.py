"""Async Postgres repository for the LLM telemetry ledger."""

from __future__ import annotations

from datetime import datetime
from decimal import Decimal
from typing import Any
from uuid import UUID

import asyncpg

from job_engine.domain.text import ensure_utc
from job_engine.llm.errors import LLMErrorType
from job_engine.llm.models import LLMCallRecord, TelemetryListFilters

_INSERT_SQL = """
INSERT INTO llm_calls (
    id,
    request_id,
    task_name,
    provider,
    model,
    prompt_tokens,
    completion_tokens,
    cached_tokens,
    reasoning_tokens,
    estimated_cost_usd,
    latency_ms,
    ttft_ms,
    is_streaming,
    is_batch,
    status,
    error_type,
    error_message
) VALUES (
    $1, $2, $3, $4, $5, $6, $7, $8, $9, $10, $11, $12, $13, $14, $15, $16, $17
)
RETURNING created_at
"""


def _row_to_record(row: asyncpg.Record) -> LLMCallRecord:
    created_at = row["created_at"]
    created_iso = None
    if isinstance(created_at, datetime):
        created_iso = ensure_utc(created_at).isoformat()
    error_type = row["error_type"]
    return LLMCallRecord(
        id=str(row["id"]),
        request_id=row["request_id"],
        task_name=row["task_name"],
        provider=row["provider"],
        model=row["model"],
        prompt_tokens=row["prompt_tokens"],
        completion_tokens=row["completion_tokens"],
        cached_tokens=row["cached_tokens"],
        reasoning_tokens=row["reasoning_tokens"],
        estimated_cost_usd=Decimal(str(row["estimated_cost_usd"])),
        latency_ms=float(row["latency_ms"]),
        ttft_ms=float(row["ttft_ms"]) if row["ttft_ms"] is not None else None,
        is_streaming=bool(row["is_streaming"]),
        is_batch=bool(row["is_batch"]),
        status=row["status"],
        error_type=LLMErrorType(error_type) if error_type else None,
        error_message=row["error_message"],
        created_at=created_iso,
    )


class PostgresTelemetryRepository:
    """Postgres-backed LLM call ledger."""

    def __init__(self, pool: asyncpg.Pool) -> None:
        self._pool = pool

    async def record(self, call: LLMCallRecord) -> LLMCallRecord:
        async with self._pool.acquire() as connection:
            created_at = await connection.fetchval(
                _INSERT_SQL,
                UUID(call.id),
                call.request_id,
                call.task_name,
                call.provider,
                call.model,
                call.prompt_tokens,
                call.completion_tokens,
                call.cached_tokens,
                call.reasoning_tokens,
                call.estimated_cost_usd,
                call.latency_ms,
                call.ttft_ms,
                call.is_streaming,
                call.is_batch,
                call.status,
                call.error_type.value if call.error_type else None,
                call.error_message,
            )
        created_iso = call.created_at
        if isinstance(created_at, datetime):
            created_iso = ensure_utc(created_at).isoformat()
        return call.model_copy(update={"created_at": created_iso})

    async def list_calls(self, filters: TelemetryListFilters | None = None) -> list[LLMCallRecord]:
        filters = filters or TelemetryListFilters()
        clauses: list[str] = []
        args: list[Any] = []

        def add_clause(sql: str, value: Any) -> None:
            args.append(value)
            clauses.append(sql.format(idx=len(args)))

        if filters.model:
            add_clause("model = ${idx}", filters.model)
        if filters.task_name:
            add_clause("task_name = ${idx}", filters.task_name)
        if filters.status:
            add_clause("status = ${idx}", filters.status)

        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        args.append(filters.limit)
        sql = f"""
            SELECT *
            FROM llm_calls
            {where}
            ORDER BY created_at DESC
            LIMIT ${len(args)}
        """
        async with self._pool.acquire() as connection:
            rows = await connection.fetch(sql, *args)
        return [_row_to_record(row) for row in rows]

    async def list_all(self) -> list[LLMCallRecord]:
        async with self._pool.acquire() as connection:
            rows = await connection.fetch("SELECT * FROM llm_calls ORDER BY created_at ASC")
        return [_row_to_record(row) for row in rows]
