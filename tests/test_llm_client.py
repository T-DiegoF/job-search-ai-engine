"""Instrumented client: retries, streaming, cache accounting, and failed-call telemetry."""

from __future__ import annotations

from decimal import Decimal

import pytest

from job_engine.db.telemetry_memory import InMemoryTelemetryRepository
from job_engine.llm.client import InstrumentedLLMClient
from job_engine.llm.errors import LLMError, LLMErrorType
from job_engine.llm.models import (
    BatchJobRequest,
    ChatMessage,
    LLMRequest,
    SamplingConfig,
)
from job_engine.llm.providers.mock import MockLLMProvider


async def _no_sleep(_delay: float) -> None:
    return None


def _request(model: str = "mock-economy", task_name: str = "unit") -> LLMRequest:
    return LLMRequest(
        model=model,
        messages=[
            ChatMessage(role="system", content="You extract facts."),
            ChatMessage(role="user", content="Remote Python role in LATAM."),
        ],
        sampling=SamplingConfig(temperature=0.0, max_tokens=32, seed=7),
        task_name=task_name,
    )


@pytest.fixture
def ledger() -> InMemoryTelemetryRepository:
    return InMemoryTelemetryRepository()


async def test_complete_records_success_telemetry(ledger: InMemoryTelemetryRepository) -> None:
    client = InstrumentedLLMClient(MockLLMProvider(latency_ms=0), ledger, sleeper=_no_sleep)
    response = await client.complete(_request())
    rows = await ledger.list_all()
    assert response.content.startswith("mock:unit:")
    assert len(rows) == 1
    assert rows[0].status == "success"
    assert rows[0].prompt_tokens > 0
    assert rows[0].estimated_cost_usd > Decimal("0")
    assert rows[0].task_name == "unit"


async def test_context_overflow_is_recorded_without_provider_call(
    ledger: InMemoryTelemetryRepository,
) -> None:
    provider = MockLLMProvider(latency_ms=0)
    client = InstrumentedLLMClient(provider, ledger, sleeper=_no_sleep)
    request = LLMRequest(
        model="mock-tiny",
        messages=[ChatMessage(role="user", content="overflow " * 80)],
        sampling=SamplingConfig(max_tokens=16),
        task_name="overflow",
    )
    with pytest.raises(LLMError) as exc_info:
        await client.complete(request)
    assert exc_info.value.error_type == LLMErrorType.CONTEXT_OVERFLOW
    assert provider.calls == []
    rows = await ledger.list_all()
    assert rows[0].status == "error"
    assert rows[0].error_type == LLMErrorType.CONTEXT_OVERFLOW


async def test_retry_recovers_from_rate_limit(ledger: InMemoryTelemetryRepository) -> None:
    provider = MockLLMProvider(
        latency_ms=0,
        error_sequence=[LLMErrorType.RATE_LIMIT, LLMErrorType.TIMEOUT],
    )
    client = InstrumentedLLMClient(provider, ledger, max_attempts=3, sleeper=_no_sleep)
    response = await client.complete(_request())
    assert response.content
    assert len(provider.calls) == 3
    rows = await ledger.list_all()
    assert len(rows) == 1
    assert rows[0].status == "success"


async def test_non_retryable_auth_error_is_recorded(
    ledger: InMemoryTelemetryRepository,
) -> None:
    provider = MockLLMProvider(latency_ms=0, error_sequence=[LLMErrorType.AUTH_ERROR])
    client = InstrumentedLLMClient(provider, ledger, max_attempts=3, sleeper=_no_sleep)
    with pytest.raises(LLMError) as exc_info:
        await client.complete(_request())
    assert exc_info.value.error_type == LLMErrorType.AUTH_ERROR
    assert len(provider.calls) == 1
    rows = await ledger.list_all()
    assert rows[0].status == "error"
    assert rows[0].error_type == LLMErrorType.AUTH_ERROR


async def test_streaming_measures_ttft_assembles_chunks_and_writes_ledger(
    ledger: InMemoryTelemetryRepository,
) -> None:
    provider = MockLLMProvider(latency_ms=8, ttft_ms=2, stream_chunk_size=4)
    client = InstrumentedLLMClient(provider, ledger, sleeper=_no_sleep)
    chunks = [chunk async for chunk in client.stream(_request(task_name="stream"))]
    text = "".join(chunk.text for chunk in chunks if chunk.type == "text")
    assert text.startswith("mock:stream:")
    assert any(chunk.type == "usage" for chunk in chunks)
    rows = await ledger.list_all()
    assert rows[0].is_streaming is True
    assert rows[0].ttft_ms is not None
    assert rows[0].ttft_ms >= 0
    assert rows[0].latency_ms >= rows[0].ttft_ms
    assert rows[0].status == "success"


async def test_prompt_cache_tokens_reduce_estimated_cost(
    ledger: InMemoryTelemetryRepository,
) -> None:
    cached = MockLLMProvider(latency_ms=0, cached_tokens=20)
    uncached = MockLLMProvider(latency_ms=0, cached_tokens=0)
    cached_client = InstrumentedLLMClient(cached, ledger, sleeper=_no_sleep)
    uncached_ledger = InMemoryTelemetryRepository()
    uncached_client = InstrumentedLLMClient(uncached, uncached_ledger, sleeper=_no_sleep)
    cached_response = await cached_client.complete(_request())
    uncached_response = await uncached_client.complete(_request())
    assert cached_response.usage.cached_tokens == 20
    assert cached_response.estimated_cost_usd < uncached_response.estimated_cost_usd


async def test_batch_interface_applies_discount(ledger: InMemoryTelemetryRepository) -> None:
    client = InstrumentedLLMClient(MockLLMProvider(latency_ms=0), ledger, sleeper=_no_sleep)
    single = await client.complete(_request(task_name="batch-item"))
    batch = await client.submit_batch(
        BatchJobRequest(requests=[_request(task_name="batch-item")], task_name="batch-item")
    )
    assert batch.batch_discount_applied is True
    assert batch.results[0].estimated_cost_usd == (single.estimated_cost_usd / 2).quantize(
        Decimal("0.0000000001")
    )
    rows = await ledger.list_all()
    assert any(row.is_batch for row in rows)


async def test_reasoning_model_records_reasoning_tokens(
    ledger: InMemoryTelemetryRepository,
) -> None:
    client = InstrumentedLLMClient(
        MockLLMProvider(latency_ms=0, completion_tokens=10, reasoning_tokens=6),
        ledger,
        sleeper=_no_sleep,
    )
    response = await client.complete(_request(model="mock-reasoning"))
    assert response.usage.reasoning_tokens == 6
    rows = await ledger.list_all()
    assert rows[0].reasoning_tokens == 6
