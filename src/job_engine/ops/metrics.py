"""Aggregate cost per application, stage spend, latency, cache, fallback, and eval health."""

from __future__ import annotations

from decimal import Decimal

from job_engine.llm.pricing import quantize_usd
from job_engine.llm.telemetry import percentile
from job_engine.ops.models import (
    CacheStats,
    EvalHealth,
    OpsAlert,
    OpsDashboard,
    PipelineStage,
    SpanRecord,
    StageCost,
)

STAGE_BY_TASK: dict[str, PipelineStage] = {
    "extract": "extract",
    "job_extraction": "extract",
    "research": "research",
    "company_research": "research",
    "rag_draft": "rag_draft",
    "application_generation": "rag_draft",
    "interview": "interview",
    "interview_feedback": "interview",
}

STAGES: tuple[PipelineStage, ...] = ("extract", "research", "rag_draft", "interview")


class CallObservation:
    """One completed LLM or cache observation used by the aggregator."""

    def __init__(
        self,
        *,
        task_name: str,
        cost_usd: Decimal,
        latency_ms: float,
        cache_hit: bool,
        fallback_used: bool,
    ) -> None:
        self.task_name = task_name
        self.cost_usd = cost_usd
        self.latency_ms = latency_ms
        self.cache_hit = cache_hit
        self.fallback_used = fallback_used


class OpsMetricsAggregator:
    """Compute the production dashboard from recorded call observations."""

    def __init__(self) -> None:
        self._observations: list[CallObservation] = []
        self.applications_generated = 0

    def record(self, observation: CallObservation) -> None:
        self._observations.append(observation)

    def add_applications(self, count: int) -> None:
        self.applications_generated += count

    def observations(self) -> list[CallObservation]:
        return list(self._observations)

    def dashboard(
        self,
        *,
        cache_stats: CacheStats,
        eval_health: EvalHealth,
        active_alerts: list[OpsAlert],
        recent_traces: list[SpanRecord],
        daily_budget_usd: Decimal,
        daily_spend_usd: Decimal,
    ) -> OpsDashboard:
        total_cost = quantize_usd(sum((item.cost_usd for item in self._observations), Decimal("0")))
        applications = self.applications_generated
        cost_per_app = (
            quantize_usd(total_cost / Decimal(applications)) if applications else Decimal("0")
        )
        latencies = [item.latency_ms for item in self._observations]
        fallback_count = sum(1 for item in self._observations if item.fallback_used)
        total_calls = len(self._observations)
        fallback_rate = (fallback_count / total_calls) if total_calls else 0.0
        return OpsDashboard(
            total_cost_usd=total_cost,
            applications_generated=applications,
            cost_per_application_usd=cost_per_app,
            cache_savings_usd=cache_stats.savings_usd,
            cache_hit_rate=cache_stats.hit_rate,
            fallback_count=fallback_count,
            fallback_rate=fallback_rate,
            p50_latency_ms=percentile(latencies, 50),
            p95_latency_ms=percentile(latencies, 95),
            stage_costs=self._stage_costs(),
            eval_health=eval_health,
            active_alerts=active_alerts,
            recent_traces=recent_traces,
            daily_budget_usd=daily_budget_usd,
            daily_spend_usd=daily_spend_usd,
        )

    def _stage_costs(self) -> list[StageCost]:
        buckets: dict[PipelineStage, list[CallObservation]] = {stage: [] for stage in STAGES}
        for item in self._observations:
            stage = STAGE_BY_TASK.get(item.task_name)
            if stage is None:
                continue
            buckets[stage].append(item)
        costs: list[StageCost] = []
        for stage in STAGES:
            rows = buckets[stage]
            costs.append(
                StageCost(
                    stage=stage,
                    cost_usd=quantize_usd(sum((row.cost_usd for row in rows), Decimal("0"))),
                    call_count=len(rows),
                )
            )
        return costs
