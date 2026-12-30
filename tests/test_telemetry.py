"""Telemetry repository filters and aggregation math."""

from __future__ import annotations

from decimal import Decimal

from job_engine.db.telemetry_memory import InMemoryTelemetryRepository
from job_engine.llm.errors import LLMErrorType
from job_engine.llm.models import LLMCallRecord, TelemetryListFilters
from job_engine.llm.telemetry import percentile, summarize_calls


def _record(**overrides: object) -> LLMCallRecord:
    payload: dict[str, object] = {
        "id": "11111111-1111-1111-1111-111111111111",
        "request_id": "req",
        "task_name": "job_extraction",
        "provider": "mock",
        "model": "mock-economy",
        "prompt_tokens": 100,
        "completion_tokens": 20,
        "cached_tokens": 0,
        "reasoning_tokens": 0,
        "estimated_cost_usd": Decimal("0.0000200000"),
        "latency_ms": 10.0,
        "status": "success",
    }
    payload.update(overrides)
    return LLMCallRecord.model_validate(payload)


async def test_memory_ledger_filters_by_model_task_and_status() -> None:
    ledger = InMemoryTelemetryRepository()
    await ledger.record(_record(id="11111111-1111-1111-1111-111111111111"))
    await ledger.record(
        _record(
            id="22222222-2222-2222-2222-222222222222",
            model="mock-balanced",
            task_name="company_brief",
            status="error",
            error_type=LLMErrorType.TIMEOUT,
            error_message="timed out",
        )
    )
    by_model = await ledger.list_calls(TelemetryListFilters(model="mock-balanced"))
    by_task = await ledger.list_calls(TelemetryListFilters(task_name="job_extraction"))
    errors = await ledger.list_calls(TelemetryListFilters(status="error"))
    assert len(by_model) == 1
    assert by_model[0].model == "mock-balanced"
    assert len(by_task) == 1
    assert len(errors) == 1
    assert errors[0].error_type == LLMErrorType.TIMEOUT


def test_percentile_p50_and_p95() -> None:
    values = [10.0, 20.0, 30.0, 40.0, 50.0]
    assert percentile(values, 50) == 30.0
    assert percentile(values, 95) == 50.0
    assert percentile([], 50) == 0.0


def test_summary_error_rate_and_cache_savings() -> None:
    calls = [
        _record(latency_ms=10.0, cached_tokens=100, estimated_cost_usd=Decimal("0.0000010000")),
        _record(
            id="22222222-2222-2222-2222-222222222222",
            latency_ms=30.0,
            status="error",
            error_type=LLMErrorType.SERVER_ERROR,
            estimated_cost_usd=Decimal("0"),
        ),
        _record(
            id="33333333-3333-3333-3333-333333333333",
            model="mock-balanced",
            task_name="company_brief",
            latency_ms=50.0,
            ttft_ms=12.0,
            is_streaming=True,
        ),
    ]
    summary = summarize_calls(calls)
    assert summary.total_calls == 3
    assert summary.error_rate == 1 / 3
    economy = next(item for item in summary.by_model if item.key == "mock-economy")
    assert economy.call_count == 2
    assert economy.error_rate == 0.5
    assert economy.p50_latency_ms == 10.0
    assert economy.cache_hit_savings_usd > Decimal("0")
    brief = next(item for item in summary.by_task_name if item.key == "company_brief")
    assert brief.avg_ttft_ms == 12.0
