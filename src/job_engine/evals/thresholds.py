"""Regression-gate floors for Module 3 evals."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field

from job_engine.evals.models import CalibrationMetrics, GateFailure, MetricSnapshot


class EvalThresholds(BaseModel):
    """Minimum quality floors and maximum cost/latency budgets."""

    model_config = ConfigDict(extra="forbid")

    schema_validity_rate: float = Field(default=1.0, ge=0.0, le=1.0)
    null_preservation_rate: float = Field(default=0.98, ge=0.0, le=1.0)
    work_mode_accuracy: float = Field(default=0.90, ge=0.0, le=1.0)
    english_level_accuracy: float = Field(default=0.90, ge=0.0, le=1.0)
    seniority_accuracy: float = Field(default=0.90, ge=0.0, le=1.0)
    salary_accuracy: float = Field(default=0.90, ge=0.0, le=1.0)
    tech_stack_f1: float = Field(default=0.85, ge=0.0, le=1.0)
    hard_filter_accuracy: float = Field(default=0.90, ge=0.0, le=1.0)
    judge_pass_rate: float = Field(default=0.85, ge=0.0, le=1.0)
    judge_tpr: float = Field(default=0.80, ge=0.0, le=1.0)
    judge_tnr: float = Field(default=0.80, ge=0.0, le=1.0)
    max_p95_latency_ms: float = Field(default=5000.0, gt=0.0)
    max_total_cost_usd: float = Field(default=1.0, gt=0.0)


def default_thresholds() -> EvalThresholds:
    """Return the CI regression-gate floors."""
    return EvalThresholds()


def evaluate_gate(
    metrics: MetricSnapshot,
    calibration: CalibrationMetrics,
    thresholds: EvalThresholds | None = None,
) -> list[GateFailure]:
    """Return every metric that missed its configured floor or budget."""
    floors = thresholds or default_thresholds()
    failures: list[GateFailure] = []
    minimums = {
        "schema_validity_rate": (metrics.schema_validity_rate, floors.schema_validity_rate),
        "null_preservation_rate": (metrics.null_preservation_rate, floors.null_preservation_rate),
        "work_mode_accuracy": (metrics.work_mode_accuracy, floors.work_mode_accuracy),
        "english_level_accuracy": (
            metrics.english_level_accuracy,
            floors.english_level_accuracy,
        ),
        "seniority_accuracy": (metrics.seniority_accuracy, floors.seniority_accuracy),
        "salary_accuracy": (metrics.salary_accuracy, floors.salary_accuracy),
        "tech_stack_f1": (metrics.tech_stack_f1, floors.tech_stack_f1),
        "hard_filter_accuracy": (metrics.hard_filter_accuracy, floors.hard_filter_accuracy),
        "judge_pass_rate": (metrics.judge_pass_rate, floors.judge_pass_rate),
        "judge_tpr": (calibration.tpr, floors.judge_tpr),
        "judge_tnr": (calibration.tnr, floors.judge_tnr),
    }
    for name, (actual, floor) in minimums.items():
        if actual < floor:
            failures.append(GateFailure(metric=name, actual=actual, floor=floor, comparison="min"))
    if metrics.p95_latency_ms > floors.max_p95_latency_ms:
        failures.append(
            GateFailure(
                metric="p95_latency_ms",
                actual=metrics.p95_latency_ms,
                floor=floors.max_p95_latency_ms,
                comparison="max",
            )
        )
    cost = float(metrics.total_cost_usd)
    if cost > floors.max_total_cost_usd:
        failures.append(
            GateFailure(
                metric="total_cost_usd",
                actual=cost,
                floor=floors.max_total_cost_usd,
                comparison="max",
            )
        )
    return failures
