"""SLO alert rules for budget, latency, quality, retirement, and fallback spikes."""

from __future__ import annotations

from datetime import UTC, datetime
from uuid import uuid4

from job_engine.ops.models import AlertRule, EvalHealth, OpsAlert, OpsDashboard
from job_engine.ops.store import AlertRepository

RULE_BUDGET = "daily_budget_ratio"
RULE_COST_PER_APP = "cost_per_application"
RULE_P95_LATENCY = "p95_latency_ms"
RULE_EVAL_REGRESSION = "eval_regression"
RULE_REDTEAM = "redteam_failure"
RULE_DEPRECATED_MODEL = "deprecated_model_used"
RULE_FALLBACK_SPIKE = "fallback_spike"

DEFAULT_RULES: tuple[AlertRule, ...] = (
    AlertRule(
        rule_id=RULE_BUDGET,
        description="Daily budget consumption exceeds 80 percent",
        severity="warning",
        threshold=0.80,
    ),
    AlertRule(
        rule_id=RULE_COST_PER_APP,
        description="Cost per generated application exceeds the SLO",
        severity="warning",
        threshold=0.05,
    ),
    AlertRule(
        rule_id=RULE_P95_LATENCY,
        description="p95 LLM latency exceeds the SLO",
        severity="warning",
        threshold=2500.0,
    ),
    AlertRule(
        rule_id=RULE_EVAL_REGRESSION,
        description="Extraction pass rate fell below the continuous-eval floor",
        severity="critical",
        threshold=0.90,
    ),
    AlertRule(
        rule_id=RULE_REDTEAM,
        description="Red-team pass rate fell below 100 percent",
        severity="critical",
        threshold=1.0,
    ),
    AlertRule(
        rule_id=RULE_DEPRECATED_MODEL,
        description="A deprecated or retired model id was requested",
        severity="info",
        threshold=1.0,
    ),
    AlertRule(
        rule_id=RULE_FALLBACK_SPIKE,
        description="Fallback rate exceeded the SLO",
        severity="warning",
        threshold=0.20,
    ),
)


def _now_iso() -> str:
    return datetime.now(UTC).isoformat()


class AlertEngine:
    """Evaluate SLO rules and persist firing alerts."""

    def __init__(
        self,
        store: AlertRepository,
        *,
        rules: tuple[AlertRule, ...] = DEFAULT_RULES,
    ) -> None:
        self._store = store
        self._rules = {rule.rule_id: rule for rule in rules}

    async def emit(
        self,
        rule_id: str,
        *,
        observed_value: float,
        message: str,
    ) -> OpsAlert:
        rule = self._rules[rule_id]
        alert = OpsAlert(
            alert_id=str(uuid4()),
            rule_id=rule.rule_id,
            severity=rule.severity,
            status="firing",
            message=message,
            observed_value=observed_value,
            threshold=rule.threshold,
            created_at=_now_iso(),
        )
        return await self._store.record(alert)

    async def evaluate_dashboard(self, dashboard: OpsDashboard) -> list[OpsAlert]:
        fired: list[OpsAlert] = []
        budget_ratio = 0.0
        if dashboard.daily_budget_usd > 0:
            budget_ratio = float(dashboard.daily_spend_usd / dashboard.daily_budget_usd)
        fired.extend(await self._maybe_fire_above(RULE_BUDGET, budget_ratio, "Daily budget"))
        fired.extend(
            await self._maybe_fire_above(
                RULE_COST_PER_APP,
                float(dashboard.cost_per_application_usd),
                "Cost per application",
            )
        )
        fired.extend(
            await self._maybe_fire_above(RULE_P95_LATENCY, dashboard.p95_latency_ms, "p95 latency")
        )
        fired.extend(await self._evaluate_quality(dashboard.eval_health))
        fired.extend(
            await self._maybe_fire_above(
                RULE_FALLBACK_SPIKE,
                dashboard.fallback_rate,
                "Fallback rate",
            )
        )
        return fired

    async def note_deprecated_model(self, model_id: str) -> OpsAlert:
        return await self.emit(
            RULE_DEPRECATED_MODEL,
            observed_value=1.0,
            message=f"Deprecated model '{model_id}' was requested and migrated.",
        )

    async def note_budget_stop(self, spend_usd: float, budget_usd: float) -> OpsAlert:
        ratio = (spend_usd / budget_usd) if budget_usd else 1.0
        return await self.emit(
            RULE_BUDGET,
            observed_value=ratio,
            message="Daily USD budget hard-stopped a non-essential LLM call.",
        )

    async def list_alerts(self, *, limit: int = 100) -> list[OpsAlert]:
        return await self._store.list_alerts(limit=limit)

    async def _evaluate_quality(self, health: EvalHealth) -> list[OpsAlert]:
        fired: list[OpsAlert] = []
        extraction_rule = self._rules[RULE_EVAL_REGRESSION]
        if health.extraction_pass_rate < extraction_rule.threshold:
            fired.append(
                await self.emit(
                    RULE_EVAL_REGRESSION,
                    observed_value=health.extraction_pass_rate,
                    message="Extraction pass rate regressed below the continuous-eval floor.",
                )
            )
        redteam_rule = self._rules[RULE_REDTEAM]
        if health.redteam_pass_rate < redteam_rule.threshold:
            fired.append(
                await self.emit(
                    RULE_REDTEAM,
                    observed_value=health.redteam_pass_rate,
                    message="Red-team battery failed during continuous evaluation.",
                )
            )
        return fired

    async def _maybe_fire_above(
        self,
        rule_id: str,
        observed: float,
        label: str,
    ) -> list[OpsAlert]:
        rule = self._rules[rule_id]
        if observed <= rule.threshold:
            return []
        alert = await self.emit(
            rule_id,
            observed_value=observed,
            message=f"{label} {observed} exceeded threshold {rule.threshold}.",
        )
        return [alert]
