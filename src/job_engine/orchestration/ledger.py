"""Helpers for reading LLM ledger counts and spend."""

from __future__ import annotations

from decimal import Decimal

from job_engine.db.telemetry import TelemetryRepository
from job_engine.llm.pricing import quantize_usd


async def ledger_snapshot(telemetry: TelemetryRepository) -> tuple[int, Decimal]:
    """Return `(call_count, total_cost_usd)` from the telemetry ledger."""
    calls = await telemetry.list_all()
    total = sum((call.estimated_cost_usd for call in calls), Decimal("0"))
    return len(calls), quantize_usd(total)
