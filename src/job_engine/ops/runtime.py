"""Process-wide production runtime shared by the LLM client, API, and soak harness."""

from __future__ import annotations

from job_engine.llm.providers.mock import MockLLMProvider
from job_engine.ops.alerts import AlertEngine
from job_engine.ops.cache import ResponseCache
from job_engine.ops.eval_monitor import ContinuousEvalMonitor
from job_engine.ops.limits import UsageLimiter
from job_engine.ops.metrics import CallObservation, OpsMetricsAggregator
from job_engine.ops.models import EvalHealth, OpsAlert, OpsDashboard
from job_engine.ops.routing import ModelRegistry, ModelRouter
from job_engine.ops.store import AlertRepository
from job_engine.ops.store_memory import InMemoryAlertRepository
from job_engine.ops.tracing import JobEngineTracer, get_tracer, reset_tracer


class OpsRuntime:
    """Holds tracing, cache, routing, limits, metrics, alerts, and eval health."""

    def __init__(
        self,
        *,
        alert_store: AlertRepository | None = None,
        guards_enabled: bool = False,
        fallback_provider: MockLLMProvider | None = None,
    ) -> None:
        store = alert_store or InMemoryAlertRepository()
        self.guards_enabled = guards_enabled
        self.tracer: JobEngineTracer = get_tracer()
        self.cache = ResponseCache()
        self.registry = ModelRegistry()
        self.fallback_provider = fallback_provider or MockLLMProvider(latency_ms=0)
        self.router = ModelRouter(
            self.registry,
            primary=MockLLMProvider(latency_ms=0),
            fallback=self.fallback_provider,
        )
        self.limiter = UsageLimiter()
        self.metrics = OpsMetricsAggregator()
        self.alerts = AlertEngine(store)
        self.eval_monitor = ContinuousEvalMonitor()
        self.alert_store = store

    def enable_guards(self) -> None:
        self.guards_enabled = True

    def record_call(self, observation: CallObservation) -> None:
        self.metrics.record(observation)

    async def dashboard(self) -> OpsDashboard:
        alerts = await self.alerts.list_alerts(limit=50)
        active = [alert for alert in alerts if alert.status == "firing"]
        health: EvalHealth = self.eval_monitor.placeholder()
        return self.metrics.dashboard(
            cache_stats=self.cache.stats(),
            eval_health=health,
            active_alerts=active,
            recent_traces=self.tracer.recent_spans(limit=20),
            daily_budget_usd=self.limiter.daily_budget_usd,
            daily_spend_usd=self.limiter.daily_spend_usd,
        )

    async def evaluate_alerts(self) -> list[OpsAlert]:
        dashboard = await self.dashboard()
        return await self.alerts.evaluate_dashboard(dashboard)


_RUNTIME: OpsRuntime | None = None


def get_ops_runtime() -> OpsRuntime:
    """Return the process runtime, creating a tracing-only instance on first use."""
    global _RUNTIME
    if _RUNTIME is None:
        _RUNTIME = OpsRuntime()
    return _RUNTIME


def set_ops_runtime(runtime: OpsRuntime) -> OpsRuntime:
    """Replace the process runtime. Used by the API lifespan and soak harness."""
    global _RUNTIME
    _RUNTIME = runtime
    return runtime


def reset_ops_runtime(*, guards_enabled: bool = False) -> OpsRuntime:
    """Rebuild an isolated runtime and clear collected traces."""
    reset_tracer()
    runtime = OpsRuntime(guards_enabled=guards_enabled)
    return set_ops_runtime(runtime)
