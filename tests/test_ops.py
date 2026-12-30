"""Module 11 tracing, cache, routing, limits, alerts, API, CLI, and soak tests."""

from __future__ import annotations

import math
from decimal import Decimal

import pytest
from fastapi.testclient import TestClient

from job_engine.cli import main
from job_engine.db.telemetry_memory import InMemoryTelemetryRepository
from job_engine.llm.client import InstrumentedLLMClient
from job_engine.llm.errors import LLMErrorType
from job_engine.llm.models import ChatMessage, LLMRequest
from job_engine.llm.providers.mock import MockLLMProvider
from job_engine.ops.alerts import RULE_BUDGET, AlertEngine
from job_engine.ops.cache import ResponseCache
from job_engine.ops.errors import BudgetExceededError
from job_engine.ops.limits import UsageLimiter
from job_engine.ops.models import EvalHealth, OpsDashboard
from job_engine.ops.routing import LEGACY_MINI_MODEL, LEGACY_MOCK_MODEL, ModelRegistry, ModelRouter
from job_engine.ops.runtime import reset_ops_runtime
from job_engine.ops.soak import run_soak
from job_engine.ops.store_memory import InMemoryAlertRepository
from job_engine.ops.tracing import (
    ATTR_CACHE_HIT,
    ATTR_COST,
    ATTR_FALLBACK,
    ATTR_GEN_AI_MODEL,
    ATTR_GEN_AI_SYSTEM,
    ATTR_STEP,
    get_tracer,
)


def _request(content: str = "Extract the title.", model: str = "mock-economy") -> LLMRequest:
    return LLMRequest(
        model=model,
        messages=[ChatMessage(role="user", content=content)],
        task_name="extract",
    )


async def test_tracing_records_w3c_hierarchy_and_genai_attributes() -> None:
    reset_ops_runtime()
    tracer = get_tracer()
    with tracer.start_span("parent", attributes={ATTR_STEP: "daily"}):
        ledger = InMemoryTelemetryRepository()
        client = InstrumentedLLMClient(MockLLMProvider(latency_ms=0), ledger, max_attempts=1)
        await client.complete(_request())
    spans = tracer.recent_spans(limit=10)
    child = next(span for span in spans if span.name == "llm.complete")
    parent = next(span for span in spans if span.name == "parent")
    assert len(child.trace_id) == 32
    assert len(child.span_id) == 16
    assert child.parent_span_id == parent.span_id
    assert child.trace_id == parent.trace_id
    assert child.traceparent.startswith("00-")
    assert child.attributes[ATTR_GEN_AI_SYSTEM] == "mock"
    assert child.attributes[ATTR_GEN_AI_MODEL] == "mock-economy"
    assert ATTR_STEP in child.attributes
    assert ATTR_COST in child.attributes
    assert child.attributes[ATTR_CACHE_HIT] is False
    assert child.attributes[ATTR_FALLBACK] is False


async def test_response_cache_hit_miss_ttl_and_zero_cost() -> None:
    cache = ResponseCache(ttl_seconds=10)
    request = _request()
    assert cache.lookup(request, now=100.0) is None
    runtime = reset_ops_runtime(guards_enabled=True)
    ledger = InMemoryTelemetryRepository()
    client = InstrumentedLLMClient(
        MockLLMProvider(latency_ms=0),
        ledger,
        max_attempts=1,
        ops=runtime,
    )
    first = await client.complete(request)
    second = await client.complete(request)
    assert first.estimated_cost_usd > 0
    assert second.estimated_cost_usd == Decimal("0")
    assert second.provider == "cache"
    stats = runtime.cache.stats()
    assert stats.hits >= 1
    assert stats.savings_usd > 0
    cache.store(request, first, now=100.0)
    hit = cache.lookup(request, now=105.0)
    assert hit is not None
    expired = cache.lookup(request, now=120.0)
    assert expired is None


async def test_router_falls_back_when_primary_raises_rate_limit() -> None:
    runtime = reset_ops_runtime(guards_enabled=True)
    primary = MockLLMProvider(latency_ms=0, error_sequence=[LLMErrorType.RATE_LIMIT])
    runtime.fallback_provider = MockLLMProvider(latency_ms=0)
    runtime.router = ModelRouter(
        runtime.registry,
        primary=primary,
        fallback=runtime.fallback_provider,
    )
    client = InstrumentedLLMClient(
        primary,
        InMemoryTelemetryRepository(),
        max_attempts=1,
        ops=runtime,
    )
    response = await client.complete(_request("fallback please"))
    assert response.content.startswith("mock:")
    assert runtime.router.fallback_count == 1
    spans = runtime.tracer.recent_spans(limit=5)
    llm_span = next(span for span in spans if span.name == "llm.complete")
    assert llm_span.attributes[ATTR_FALLBACK] is True


def test_registry_migrates_deprecated_and_retired_models() -> None:
    registry = ModelRegistry()
    resolved, record, migrated = registry.resolve(LEGACY_MINI_MODEL)
    assert migrated is True
    assert resolved == "gpt-4.1-mini"
    assert record is not None
    assert record.deprecation_warning is not None
    retired, _, retired_migrated = registry.resolve("mock-economy-retired")
    assert retired_migrated is True
    assert retired == "mock-economy"
    live, _, live_migrated = registry.resolve(LEGACY_MOCK_MODEL)
    assert live_migrated is True
    assert live == "mock-economy"


async def test_daily_budget_hard_stops_non_essential_calls() -> None:
    limiter = UsageLimiter(
        capacity=10,
        refill_per_second=1,
        daily_budget_usd=Decimal("0.0000001000"),
    )
    limiter.record_spend(Decimal("0.0000000900"))
    with pytest.raises(BudgetExceededError):
        limiter.acquire(estimated_cost_usd=Decimal("0.0000000200"), essential=True)
    limiter_warn = UsageLimiter(
        capacity=10,
        refill_per_second=1,
        daily_budget_usd=Decimal("1.00"),
    )
    limiter_warn.record_spend(Decimal("0.85"))
    with pytest.raises(BudgetExceededError):
        limiter_warn.acquire(estimated_cost_usd=Decimal("0.01"), essential=False)


async def test_alert_engine_fires_budget_rule() -> None:
    store = InMemoryAlertRepository()
    engine = AlertEngine(store)
    dashboard = OpsDashboard(
        total_cost_usd=Decimal("1"),
        applications_generated=1,
        cost_per_application_usd=Decimal("1"),
        cache_savings_usd=Decimal("0"),
        cache_hit_rate=0.0,
        fallback_count=0,
        fallback_rate=0.0,
        p50_latency_ms=1.0,
        p95_latency_ms=1.0,
        stage_costs=[],
        eval_health=EvalHealth(
            extraction_pass_rate=1.0,
            faithfulness_unsupported_claims=0,
            retrieval_ndcg_at_10=1.0,
            redteam_pass_rate=1.0,
            healthy=True,
        ),
        active_alerts=[],
        recent_traces=[],
        daily_budget_usd=Decimal("1.00"),
        daily_spend_usd=Decimal("0.90"),
    )
    fired = await engine.evaluate_dashboard(dashboard)
    assert any(alert.rule_id == RULE_BUDGET for alert in fired)


def test_ops_api_endpoints(api_client: TestClient) -> None:
    dashboard = api_client.get("/ops/dashboard")
    assert dashboard.status_code == 200
    body = dashboard.json()
    assert "cost_per_application_usd" in body
    traces = api_client.get("/ops/traces")
    assert traces.status_code == 200
    alerts = api_client.get("/ops/alerts")
    assert alerts.status_code == 200
    soak = api_client.post("/ops/soak", json={"days": 2})
    assert soak.status_code == 200
    payload = soak.json()
    assert payload["days_succeeded"] == 2
    refreshed = api_client.get("/ops/dashboard")
    assert refreshed.status_code == 200
    assert Decimal(str(refreshed.json()["cost_per_application_usd"])) > 0


def test_ops_report_cli(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exited:
        main(["ops-report", "--days", "2", "--format", "json"])
    assert exited.value.code == 0
    captured = capsys.readouterr()
    assert "cost_per_application_usd" in captured.out


async def test_module_11_fourteen_day_unattended_soak() -> None:
    report = await run_soak(days=14)
    assert report.days_requested == 14
    assert report.days_succeeded == 14
    assert report.unattended is True
    assert report.applications_generated == 28
    assert report.cost_per_application_usd > 0
    assert report.cache_savings_usd > 0
    assert report.fallback_recovered is True
    assert report.retirement_rerouted is True
    assert report.traces_recorded > 0
    assert report.alerts_recorded > 0
    assert all(day.succeeded and day.error is None for day in report.days)
    expected = report.total_cost_usd / Decimal(report.applications_generated)
    assert report.cost_per_application_usd == expected.quantize(Decimal("0.0000000001"))
    assert math.isclose(report.cache_hit_rate, report.dashboard.cache_hit_rate)


def test_ui_includes_production_ops_section(api_client: TestClient) -> None:
    page = api_client.get("/ui")
    assert page.status_code == 200
    assert "Production Ops" in page.text
    assert "Cost per application" in page.text
