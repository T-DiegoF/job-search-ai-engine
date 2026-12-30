"""Run the golden eval suite, calibrate the judge, and apply the CI gate."""

from __future__ import annotations

from decimal import Decimal
from pathlib import Path

from job_engine.config import Settings, get_settings
from job_engine.db.telemetry import TelemetryRepository
from job_engine.db.telemetry_memory import InMemoryTelemetryRepository
from job_engine.domain.job_card import JobCard, make_job_posting_id
from job_engine.domain.models import CandidateFilterProfile
from job_engine.evals.calibration import calibration_metrics
from job_engine.evals.checks import aggregate_checks, check_card
from job_engine.evals.dataset import load_golden_dataset
from job_engine.evals.factory import build_eval_client
from job_engine.evals.judge import JudgeError, LLMJudge
from job_engine.evals.models import (
    CalibrationMetrics,
    EvalCompareResult,
    EvalRunResult,
    ExampleTrace,
    FieldCheckResult,
    GoldenExample,
    JudgeLabel,
    JudgeVerdict,
    MetricSnapshot,
)
from job_engine.evals.prompts import JUDGE_PROMPT_ID, eval_prompt_registry
from job_engine.evals.report import failure_breakdown
from job_engine.evals.thresholds import EvalThresholds, default_thresholds, evaluate_gate
from job_engine.extract.errors import StructuredExtractionError
from job_engine.extract.pipeline import JobCardExtractor
from job_engine.filters.engine import HardFilterEngine
from job_engine.llm.models import LLMCallRecord, TelemetryListFilters

DEFAULT_EVAL_PROMPT_ID = "job_extraction/v2"


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, round((pct / 100) * (len(ordered) - 1))))
    return ordered[index]


def _cost_and_latency(calls: list[LLMCallRecord]) -> tuple[Decimal, float]:
    total = sum((call.estimated_cost_usd for call in calls), Decimal("0"))
    latencies = [call.latency_ms for call in calls]
    return total, _percentile(latencies, 95)


async def run_evals(
    *,
    prompt_version: str = DEFAULT_EVAL_PROMPT_ID,
    mode: str = "offline",
    model: str | None = None,
    dataset_path: Path | None = None,
    settings: Settings | None = None,
    telemetry: TelemetryRepository | None = None,
    thresholds: EvalThresholds | None = None,
    apply_gate: bool = True,
) -> EvalRunResult:
    """Extract, check, judge, and calibrate one prompt version against the golden set."""
    settings = settings or get_settings()
    ledger = telemetry or InMemoryTelemetryRepository()
    examples = load_golden_dataset(dataset_path)
    client = build_eval_client(settings, ledger, mode=mode)
    model_name = model or settings.llm_default_model
    extractor = JobCardExtractor(
        client,
        eval_prompt_registry(),
        default_model=model_name,
        max_repair_retries=settings.extraction_max_repair_retries,
    )
    judge = LLMJudge(client, model=model_name)
    filter_engine = HardFilterEngine(CandidateFilterProfile())
    try:
        checks, traces, judge_passes = await _score_examples(
            examples,
            extractor=extractor,
            judge=judge,
            filter_engine=filter_engine,
            prompt_version=prompt_version,
            model_name=model_name,
        )
        calibration = await _calibrate(judge, examples)
        metrics = await _metrics_from_ledger(
            ledger,
            checks,
            judge_passes=judge_passes,
        )
        gate_failures = evaluate_gate(metrics, calibration, thresholds or default_thresholds())
        if not apply_gate:
            gate_failures = []
        return EvalRunResult(
            prompt_version=prompt_version,
            judge_prompt_version=JUDGE_PROMPT_ID,
            mode=mode,
            dataset_size=len(examples),
            metrics=metrics,
            calibration=calibration,
            failure_breakdown=failure_breakdown(traces),
            traces=traces,
            gate_passed=not gate_failures,
            gate_failures=gate_failures,
        )
    finally:
        await client.aclose()


async def _score_examples(
    examples: list[GoldenExample],
    *,
    extractor: JobCardExtractor,
    judge: LLMJudge,
    filter_engine: HardFilterEngine,
    prompt_version: str,
    model_name: str,
) -> tuple[list[FieldCheckResult], list[ExampleTrace], int]:
    checks: list[FieldCheckResult] = []
    traces: list[ExampleTrace] = []
    judge_passes = 0
    for example in examples:
        check, trace, passed = await _score_one(
            example,
            extractor=extractor,
            judge=judge,
            filter_engine=filter_engine,
            prompt_version=prompt_version,
            model_name=model_name,
        )
        checks.append(check)
        traces.append(trace)
        judge_passes += passed
    return checks, traces, judge_passes


async def _score_one(
    example: GoldenExample,
    *,
    extractor: JobCardExtractor,
    judge: LLMJudge,
    filter_engine: HardFilterEngine,
    prompt_version: str,
    model_name: str,
) -> tuple[FieldCheckResult, ExampleTrace, int]:
    posting_id = make_job_posting_id(example.posting.source, example.posting.external_id)
    predicted = None
    extraction_error = None
    try:
        extracted = await extractor.extract(
            example.posting,
            prompt_version=prompt_version,
            model=model_name,
        )
        predicted = extracted.card
    except (StructuredExtractionError, KeyError) as exc:
        extraction_error = str(exc)
    check = check_card(
        example,
        predicted,
        filter_engine=filter_engine,
        schema_valid=predicted is not None,
    )
    verdict: JudgeVerdict | None = None
    categories = list(check.failure_categories)
    judge_passed = 0
    if predicted is None:
        categories.append("schema_error")
    else:
        verdict = await _judge_prediction(judge, example, predicted, posting_id)
        if verdict.verdict == "pass":
            judge_passed = 1
        else:
            categories.append(verdict.failure_category or "judge_fail")
    trace = ExampleTrace(
        example_id=example.id,
        predicted_card=predicted.model_dump(mode="json") if predicted else None,
        schema_valid=check.schema_valid,
        judge_verdict=verdict,
        failure_categories=sorted(set(categories)),
        extraction_error=extraction_error,
    )
    return check, trace, judge_passed


async def _judge_prediction(
    judge: LLMJudge,
    example: GoldenExample,
    predicted: JobCard,
    posting_id: str,
) -> JudgeVerdict:
    try:
        return await judge.evaluate(
            example.posting,
            predicted,
            posting_id=posting_id,
        )
    except JudgeError as exc:
        return JudgeVerdict(
            verdict="fail",
            rationale=str(exc),
            failure_category="schema_error",
        )


async def _metrics_from_ledger(
    ledger: TelemetryRepository,
    checks: list[FieldCheckResult],
    *,
    judge_passes: int,
) -> MetricSnapshot:
    extraction_calls = await ledger.list_calls(
        TelemetryListFilters(task_name="job_extraction", limit=500)
    )
    judge_calls = await ledger.list_calls(TelemetryListFilters(task_name="eval_judge", limit=500))
    total_cost, p95 = _cost_and_latency(extraction_calls + judge_calls)
    return aggregate_checks(
        checks,
        judge_passes=judge_passes,
        p95_latency_ms=p95,
        total_cost_usd=total_cost,
        extraction_calls=len(extraction_calls),
        judge_calls=len(judge_calls),
    )


async def _calibrate(judge: LLMJudge, examples: list[GoldenExample]) -> CalibrationMetrics:
    human_labels: list[JudgeLabel] = []
    judge_labels: list[JudgeLabel] = []
    for example in examples:
        posting_id = make_job_posting_id(example.posting.source, example.posting.external_id)
        try:
            verdict = await judge.evaluate(
                example.posting,
                example.calibration_card,
                posting_id=posting_id,
            )
            judge_label: JudgeLabel = verdict.verdict
        except JudgeError:
            judge_label = "fail"
        human_labels.append(example.human_judge_verdict)
        judge_labels.append(judge_label)
    return calibration_metrics(human_labels, judge_labels)


async def compare_prompts(
    baseline_version: str,
    candidate_version: str,
    *,
    mode: str = "offline",
    model: str | None = None,
    dataset_path: Path | None = None,
    settings: Settings | None = None,
    thresholds: EvalThresholds | None = None,
    apply_gate: bool = True,
) -> EvalCompareResult:
    """Run two prompt versions and compute metric deltas."""
    baseline = await run_evals(
        prompt_version=baseline_version,
        mode=mode,
        model=model,
        dataset_path=dataset_path,
        settings=settings,
        thresholds=thresholds,
        apply_gate=apply_gate,
    )
    candidate = await run_evals(
        prompt_version=candidate_version,
        mode=mode,
        model=model,
        dataset_path=dataset_path,
        settings=settings,
        thresholds=thresholds,
        apply_gate=apply_gate,
    )
    deltas = {
        "schema_validity_rate": (
            candidate.metrics.schema_validity_rate - baseline.metrics.schema_validity_rate
        ),
        "null_preservation_rate": (
            candidate.metrics.null_preservation_rate - baseline.metrics.null_preservation_rate
        ),
        "work_mode_accuracy": (
            candidate.metrics.work_mode_accuracy - baseline.metrics.work_mode_accuracy
        ),
        "english_level_accuracy": (
            candidate.metrics.english_level_accuracy - baseline.metrics.english_level_accuracy
        ),
        "seniority_accuracy": (
            candidate.metrics.seniority_accuracy - baseline.metrics.seniority_accuracy
        ),
        "salary_accuracy": candidate.metrics.salary_accuracy - baseline.metrics.salary_accuracy,
        "tech_stack_f1": candidate.metrics.tech_stack_f1 - baseline.metrics.tech_stack_f1,
        "judge_pass_rate": candidate.metrics.judge_pass_rate - baseline.metrics.judge_pass_rate,
    }
    return EvalCompareResult(baseline=baseline, candidate=candidate, deltas=deltas)
