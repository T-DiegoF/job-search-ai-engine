"""14-day unattended soak simulator with cache reuse, fallback, and retirement drills."""

from __future__ import annotations

from collections.abc import AsyncIterator
from decimal import Decimal

from job_engine.db.telemetry_memory import InMemoryTelemetryRepository
from job_engine.llm.client import InstrumentedLLMClient
from job_engine.llm.errors import LLMError, LLMErrorType
from job_engine.llm.models import (
    BatchJobRequest,
    BatchJobResult,
    ChatMessage,
    LLMRequest,
    LLMResponse,
    StreamChunk,
)
from job_engine.llm.pricing import quantize_usd
from job_engine.llm.protocol import LLMProvider
from job_engine.llm.providers.mock import MockLLMProvider
from job_engine.ops.limits import UsageLimiter
from job_engine.ops.models import SoakDayResult, SoakReport
from job_engine.ops.routing import LEGACY_MOCK_MODEL, ModelRouter
from job_engine.ops.runtime import OpsRuntime, reset_ops_runtime
from job_engine.ops.tracing import ATTR_STEP

APPLICATIONS_PER_DAY = 2
OUTAGE_DAY = 5
RETIREMENT_DAY = 8
SHARED_EXTRACT_PROMPT = "Extract the job card for the recurring backend posting."
STAGE_MODELS = {
    "extract": "mock-economy",
    "research": "mock-balanced",
    "rag_draft": "mock-balanced",
    "interview": "mock-reasoning",
}
STAGE_ORDER = ("extract", "research", "rag_draft", "interview")


class OutageController:
    """Toggle an injected primary-provider outage."""

    def __init__(self) -> None:
        self.active = False


class OutageProvider:
    """Primary provider that raises a retryable error while the outage is active."""

    name = "mock-primary"

    def __init__(self, inner: LLMProvider, controller: OutageController) -> None:
        self._inner = inner
        self._controller = controller

    async def complete(self, request: LLMRequest) -> LLMResponse:
        if self._controller.active:
            raise LLMError(LLMErrorType.RATE_LIMIT, "injected primary-provider outage")
        return await self._inner.complete(request)

    def stream(self, request: LLMRequest) -> AsyncIterator[StreamChunk]:
        return self._inner.stream(request)

    async def submit_batch(self, request: BatchJobRequest) -> BatchJobResult:
        if self._controller.active:
            raise LLMError(LLMErrorType.RATE_LIMIT, "injected primary-provider outage")
        return await self._inner.submit_batch(request)

    async def aclose(self) -> None:
        await self._inner.aclose()


class SoakSimulator:
    """Run N simulated daily cycles without human intervention."""

    def __init__(self, *, days: int = 14) -> None:
        if days < 1:
            raise ValueError("days must be at least 1")
        self._days = days

    async def run(self) -> SoakReport:
        runtime = reset_ops_runtime(guards_enabled=True)
        controller = OutageController()
        primary = OutageProvider(MockLLMProvider(latency_ms=0), controller)
        fallback = MockLLMProvider(latency_ms=0)
        runtime.fallback_provider = fallback
        runtime.router = ModelRouter(
            runtime.registry,
            primary=primary,
            fallback=fallback,
        )
        runtime.limiter = UsageLimiter(capacity=2000.0, refill_per_second=200.0)
        telemetry = InMemoryTelemetryRepository()
        client = InstrumentedLLMClient(primary, telemetry, max_attempts=1)
        day_results: list[SoakDayResult] = []
        fallback_recovered = False
        retirement_rerouted = False
        unhandled = 0

        with runtime.tracer.start_span("soak.unattended", attributes={ATTR_STEP: "soak"}):
            for day in range(1, self._days + 1):
                controller.active = day == OUTAGE_DAY
                try:
                    result = await self._run_day(day, client, runtime)
                except Exception as exc:
                    unhandled += 1
                    result = SoakDayResult(
                        day=day,
                        succeeded=False,
                        applications_generated=0,
                        cost_usd=Decimal("0"),
                        cache_hits=0,
                        fallback_used=False,
                        retirement_migrated=False,
                        error=str(exc),
                    )
                if result.fallback_used:
                    fallback_recovered = True
                if result.retirement_migrated:
                    retirement_rerouted = True
                day_results.append(result)
                controller.active = False

        soak_dashboard = await runtime.dashboard()
        traces = runtime.tracer.recent_spans(limit=500)
        cache_stats = runtime.cache.stats()
        runtime.guards_enabled = False
        health = await runtime.eval_monitor.snapshot()
        dashboard = soak_dashboard.model_copy(update={"eval_health": health})
        await runtime.alerts.evaluate_dashboard(dashboard)
        alerts = await runtime.alerts.list_alerts(limit=200)
        dashboard = dashboard.model_copy(
            update={"active_alerts": [alert for alert in alerts if alert.status == "firing"]}
        )
        days_succeeded = sum(1 for item in day_results if item.succeeded)
        applications = sum(item.applications_generated for item in day_results)
        total_cost = quantize_usd(sum((item.cost_usd for item in day_results), Decimal("0")))
        cost_per_app = (
            quantize_usd(total_cost / Decimal(applications)) if applications else Decimal("0")
        )
        return SoakReport(
            days_requested=self._days,
            days_succeeded=days_succeeded,
            unattended=unhandled == 0 and days_succeeded == self._days,
            applications_generated=applications,
            total_cost_usd=total_cost,
            cost_per_application_usd=cost_per_app,
            cache_savings_usd=cache_stats.savings_usd,
            cache_hit_rate=cache_stats.hit_rate,
            fallback_recovered=fallback_recovered,
            retirement_rerouted=retirement_rerouted,
            traces_recorded=len(traces),
            alerts_recorded=len(alerts),
            p50_latency_ms=dashboard.p50_latency_ms,
            p95_latency_ms=dashboard.p95_latency_ms,
            eval_health=health,
            days=day_results,
            dashboard=dashboard,
        )

    async def _run_day(
        self,
        day: int,
        client: InstrumentedLLMClient,
        runtime: OpsRuntime,
    ) -> SoakDayResult:
        hits_before = runtime.cache.stats().hits
        fallback_before = runtime.router.fallback_count
        retirement_before = runtime.router.retirement_count
        day_cost = Decimal("0")
        with runtime.tracer.start_span(
            f"soak.day.{day}",
            attributes={ATTR_STEP: f"day-{day}"},
        ):
            for app_index in range(APPLICATIONS_PER_DAY):
                day_cost += await self._run_application(day, app_index, client)
                runtime.metrics.add_applications(1)
        hits_after = runtime.cache.stats().hits
        return SoakDayResult(
            day=day,
            succeeded=True,
            applications_generated=APPLICATIONS_PER_DAY,
            cost_usd=quantize_usd(day_cost),
            cache_hits=hits_after - hits_before,
            fallback_used=runtime.router.fallback_count > fallback_before,
            retirement_migrated=runtime.router.retirement_count > retirement_before,
        )

    async def _run_application(
        self,
        day: int,
        app_index: int,
        client: InstrumentedLLMClient,
    ) -> Decimal:
        spent = Decimal("0")
        for stage in STAGE_ORDER:
            model = STAGE_MODELS[stage]
            prompt = f"{stage} application {app_index} day {day} unique payload"
            if stage == "extract" and app_index == 0:
                prompt = SHARED_EXTRACT_PROMPT
            if stage == "extract" and day == RETIREMENT_DAY and app_index == 1:
                model = LEGACY_MOCK_MODEL
                prompt = f"Extract retired-alias posting for day {day}."
            response = await client.complete(
                LLMRequest(
                    model=model,
                    messages=[ChatMessage(role="user", content=prompt)],
                    task_name=stage,
                )
            )
            spent += response.estimated_cost_usd
        return spent


async def run_soak(*, days: int = 14) -> SoakReport:
    """Run the unattended soak harness and return the production report."""
    return await SoakSimulator(days=days).run()
