"""Typed models for traces, cache, routing, alerts, metrics, and soak reports."""

from __future__ import annotations

from decimal import Decimal
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

RouteTier = Literal["cheap", "balanced", "frontier"]
ModelStatus = Literal["active", "deprecated", "retired"]
AlertSeverity = Literal["info", "warning", "critical"]
AlertStatus = Literal["firing", "resolved"]
PipelineStage = Literal["extract", "research", "rag_draft", "interview"]


class SpanRecord(BaseModel):
    """One finished OpenTelemetry-compatible span."""

    model_config = ConfigDict(extra="forbid")

    trace_id: str
    span_id: str
    parent_span_id: str | None = None
    name: str
    traceparent: str
    start_time_unix_nano: int
    end_time_unix_nano: int
    duration_ms: float
    status: str = "ok"
    attributes: dict[str, str | int | float | bool] = Field(default_factory=dict)


class TraceListResponse(BaseModel):
    """Recent spans grouped for the ops API."""

    model_config = ConfigDict(extra="forbid")

    total_returned: int
    spans: list[SpanRecord]


class CachedResponse(BaseModel):
    """Exact-cache payload stored under a SHA-256 request key."""

    model_config = ConfigDict(extra="forbid")

    key: str
    model: str
    content: str
    prompt_tokens: int
    completion_tokens: int
    original_cost_usd: Decimal
    stored_at_unix: float
    ttl_seconds: float


class CacheStats(BaseModel):
    """Hit/miss counters and USD saved by serving cached completions."""

    model_config = ConfigDict(extra="forbid")

    hits: int = 0
    misses: int = 0
    savings_usd: Decimal = Decimal("0")
    hit_rate: float = 0.0


class ModelRecord(BaseModel):
    """Registry row for an active, deprecated, or retired model id."""

    model_config = ConfigDict(extra="forbid")

    model_id: str
    provider: str
    tier: RouteTier
    status: ModelStatus = "active"
    replacement_model_id: str | None = None
    deprecation_warning: str | None = None


class RouteDecision(BaseModel):
    """Resolved model, tier, and fallback metadata for one LLM call."""

    model_config = ConfigDict(extra="forbid")

    requested_model: str
    resolved_model: str
    tier: RouteTier
    fallback_used: bool = False
    fallback_from: str | None = None
    retirement_migrated: bool = False
    deprecation_warning: str | None = None


class AlertRule(BaseModel):
    """Configurable SLO rule evaluated by the alert engine."""

    model_config = ConfigDict(extra="forbid")

    rule_id: str
    description: str
    severity: AlertSeverity
    threshold: float


class OpsAlert(BaseModel):
    """One firing or historical SLO alert."""

    model_config = ConfigDict(extra="forbid")

    alert_id: str
    rule_id: str
    severity: AlertSeverity
    status: AlertStatus = "firing"
    message: str
    observed_value: float
    threshold: float
    created_at: str


class AlertListResponse(BaseModel):
    """Active and historical alerts."""

    model_config = ConfigDict(extra="forbid")

    active: list[OpsAlert]
    historical: list[OpsAlert]


class StageCost(BaseModel):
    """USD spend attributed to one pipeline stage."""

    model_config = ConfigDict(extra="forbid")

    stage: PipelineStage
    cost_usd: Decimal
    call_count: int


class EvalHealth(BaseModel):
    """Latest continuous-eval quality scores."""

    model_config = ConfigDict(extra="forbid")

    extraction_pass_rate: float
    faithfulness_unsupported_claims: int
    retrieval_ndcg_at_10: float
    redteam_pass_rate: float
    healthy: bool


class OpsDashboard(BaseModel):
    """Cost, quality, and latency summary for unattended production."""

    model_config = ConfigDict(extra="forbid")

    total_cost_usd: Decimal
    applications_generated: int
    cost_per_application_usd: Decimal
    cache_savings_usd: Decimal
    cache_hit_rate: float
    fallback_count: int
    fallback_rate: float
    p50_latency_ms: float
    p95_latency_ms: float
    stage_costs: list[StageCost]
    eval_health: EvalHealth
    active_alerts: list[OpsAlert]
    recent_traces: list[SpanRecord]
    daily_budget_usd: Decimal
    daily_spend_usd: Decimal


class SoakDayResult(BaseModel):
    """Outcome of one simulated unattended day."""

    model_config = ConfigDict(extra="forbid")

    day: int
    succeeded: bool
    applications_generated: int
    cost_usd: Decimal
    cache_hits: int
    fallback_used: bool
    retirement_migrated: bool
    error: str | None = None


class SoakReport(BaseModel):
    """14-day unattended soak result with exact unit economics."""

    model_config = ConfigDict(extra="forbid")

    days_requested: int
    days_succeeded: int
    unattended: bool
    applications_generated: int
    total_cost_usd: Decimal
    cost_per_application_usd: Decimal
    cache_savings_usd: Decimal
    cache_hit_rate: float
    fallback_recovered: bool
    retirement_rerouted: bool
    traces_recorded: int
    alerts_recorded: int
    p50_latency_ms: float
    p95_latency_ms: float
    eval_health: EvalHealth
    days: list[SoakDayResult]
    dashboard: OpsDashboard


class SoakRunRequest(BaseModel):
    """API payload for an N-day soak check."""

    model_config = ConfigDict(extra="forbid")

    days: int = Field(default=14, ge=1, le=30)
