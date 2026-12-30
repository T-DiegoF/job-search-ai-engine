"""Typed records for golden examples, checks, judge output, and eval runs."""

from __future__ import annotations

from decimal import Decimal
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from job_engine.domain.job_card import JobCardDraft
from job_engine.domain.models import JobPosting

JudgeLabel = Literal["pass", "fail"]
FailureCategory = Literal[
    "schema_error",
    "hallucinated_field",
    "missed_english_level",
    "wrong_english_level",
    "wrong_work_mode",
    "wrong_seniority",
    "wrong_salary",
    "stack_recall_drop",
    "hard_filter_mismatch",
    "judge_fail",
    "latency_budget",
    "cost_budget",
]


class GoldenExample(BaseModel):
    """One hand-labeled posting used by the Module 3 eval suite."""

    model_config = ConfigDict(extra="forbid")

    id: str
    posting: JobPosting
    expected_card: JobCardDraft
    expected_hard_filter_pass: bool
    human_judge_verdict: JudgeLabel
    failure_category: str | None = None
    calibration_card: JobCardDraft
    tags: list[str] = Field(default_factory=list)


class JudgeVerdict(BaseModel):
    """Binary LLM-as-a-judge result with a short rationale."""

    model_config = ConfigDict(extra="forbid")

    verdict: JudgeLabel
    rationale: str
    failure_category: str | None = None


class FieldCheckResult(BaseModel):
    """Deterministic comparison of one predicted card against ground truth."""

    model_config = ConfigDict(extra="forbid")

    example_id: str
    schema_valid: bool
    null_fields_total: int
    null_fields_preserved: int
    work_mode_match: bool
    english_level_match: bool
    seniority_match: bool
    salary_applicable: bool
    salary_match: bool
    tech_stack_f1: float
    tech_stack_jaccard: float
    hard_filter_match: bool
    failure_categories: list[str] = Field(default_factory=list)


class ConfusionMatrix(BaseModel):
    """Judge-versus-human counts. Positive class is a human pass."""

    model_config = ConfigDict(extra="forbid")

    true_pass: int = 0
    false_fail: int = 0
    false_pass: int = 0
    true_fail: int = 0

    @property
    def total(self) -> int:
        return self.true_pass + self.false_fail + self.false_pass + self.true_fail


class CalibrationMetrics(BaseModel):
    """Agreement between the LLM judge and human labels on passes and failures."""

    model_config = ConfigDict(extra="forbid")

    n: int
    tpr: float
    tnr: float
    precision: float
    f1: float
    cohens_kappa: float
    confusion_matrix: ConfusionMatrix


class MetricSnapshot(BaseModel):
    """Aggregate scores for one prompt version."""

    model_config = ConfigDict(extra="forbid")

    schema_validity_rate: float
    null_preservation_rate: float
    work_mode_accuracy: float
    english_level_accuracy: float
    seniority_accuracy: float
    salary_accuracy: float
    tech_stack_f1: float
    tech_stack_jaccard: float
    hard_filter_accuracy: float
    judge_pass_rate: float
    p95_latency_ms: float
    total_cost_usd: Decimal
    extraction_calls: int
    judge_calls: int


class GateFailure(BaseModel):
    """One threshold that the regression gate rejected."""

    model_config = ConfigDict(extra="forbid")

    metric: str
    actual: float
    floor: float
    comparison: Literal["min", "max"]


class ExampleTrace(BaseModel):
    """Per-example extraction, checks, and judge outcome for error analysis."""

    model_config = ConfigDict(extra="forbid")

    example_id: str
    predicted_card: dict[str, Any] | None = None
    schema_valid: bool
    judge_verdict: JudgeVerdict | None = None
    failure_categories: list[str] = Field(default_factory=list)
    extraction_error: str | None = None


class EvalRunResult(BaseModel):
    """Full eval suite result for one prompt version."""

    model_config = ConfigDict(extra="forbid")

    prompt_version: str
    judge_prompt_version: str
    mode: str
    dataset_size: int
    metrics: MetricSnapshot
    calibration: CalibrationMetrics
    failure_breakdown: dict[str, int]
    traces: list[ExampleTrace]
    gate_passed: bool
    gate_failures: list[GateFailure] = Field(default_factory=list)


class EvalCompareResult(BaseModel):
    """Side-by-side comparison of two prompt versions."""

    model_config = ConfigDict(extra="forbid")

    baseline: EvalRunResult
    candidate: EvalRunResult
    deltas: dict[str, float]
