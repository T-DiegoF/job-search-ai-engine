"""Markdown and JSON evaluation reports with failure taxonomy."""

from __future__ import annotations

from collections import Counter

from job_engine.evals.models import EvalCompareResult, EvalRunResult, ExampleTrace

_METRIC_TABLE_HEADER = "| Metric | Value |"
_TWO_COL_RULE = "| --- | --- |"


def failure_breakdown(traces: list[ExampleTrace]) -> dict[str, int]:
    """Count failure categories across traces."""
    counter: Counter[str] = Counter()
    for trace in traces:
        for category in trace.failure_categories:
            counter[category] += 1
    return dict(sorted(counter.items()))


def render_markdown(result: EvalRunResult) -> str:
    """Render a portfolio-ready Markdown eval report."""
    metrics = result.metrics
    calibration = result.calibration
    matrix = calibration.confusion_matrix
    lines = [
        f"# Eval report — `{result.prompt_version}`",
        "",
        f"- Mode: `{result.mode}`",
        f"- Judge prompt: `{result.judge_prompt_version}`",
        f"- Dataset size: {result.dataset_size}",
        f"- Gate: {'PASS' if result.gate_passed else 'FAIL'}",
        "",
        "## Deterministic checks",
        "",
        _METRIC_TABLE_HEADER,
        _TWO_COL_RULE,
        f"| schema_validity_rate | {metrics.schema_validity_rate:.3f} |",
        f"| null_preservation_rate | {metrics.null_preservation_rate:.3f} |",
        f"| work_mode_accuracy | {metrics.work_mode_accuracy:.3f} |",
        f"| english_level_accuracy | {metrics.english_level_accuracy:.3f} |",
        f"| seniority_accuracy | {metrics.seniority_accuracy:.3f} |",
        f"| salary_accuracy | {metrics.salary_accuracy:.3f} |",
        f"| tech_stack_f1 | {metrics.tech_stack_f1:.3f} |",
        f"| tech_stack_jaccard | {metrics.tech_stack_jaccard:.3f} |",
        f"| hard_filter_accuracy | {metrics.hard_filter_accuracy:.3f} |",
        f"| judge_pass_rate | {metrics.judge_pass_rate:.3f} |",
        f"| p95_latency_ms | {metrics.p95_latency_ms:.1f} |",
        f"| total_cost_usd | {metrics.total_cost_usd} |",
        "",
        "## Judge calibration vs human labels",
        "",
        "Positive class is a human pass. TPR is sensitivity on passes;",
        "TNR is specificity on failures.",
        "",
        _METRIC_TABLE_HEADER,
        _TWO_COL_RULE,
        f"| n | {calibration.n} |",
        f"| TPR | {calibration.tpr:.3f} |",
        f"| TNR | {calibration.tnr:.3f} |",
        f"| precision | {calibration.precision:.3f} |",
        f"| F1 | {calibration.f1:.3f} |",
        f"| Cohen's kappa | {calibration.cohens_kappa:.3f} |",
        "",
        "|  | Human pass | Human fail |",
        "| --- | --- | --- |",
        f"| Judge pass | {matrix.true_pass} | {matrix.false_pass} |",
        f"| Judge fail | {matrix.false_fail} | {matrix.true_fail} |",
        "",
        "## Failure breakdown",
        "",
    ]
    if result.failure_breakdown:
        lines.extend(["| Category | Count |", _TWO_COL_RULE])
        for category, count in result.failure_breakdown.items():
            lines.append(f"| {category} | {count} |")
    else:
        lines.append("No extraction or judge failures.")
    if result.gate_failures:
        lines.extend(["", "## Gate failures", ""])
        for failure in result.gate_failures:
            lines.append(
                f"- `{failure.metric}` actual={failure.actual:.3f} "
                f"{failure.comparison} floor={failure.floor:.3f}"
            )
    return "\n".join(lines) + "\n"


def render_compare_markdown(result: EvalCompareResult) -> str:
    """Render a side-by-side comparison of two prompt versions."""
    lines = [
        "# Prompt comparison",
        "",
        f"- Baseline: `{result.baseline.prompt_version}` "
        f"gate={'PASS' if result.baseline.gate_passed else 'FAIL'}",
        f"- Candidate: `{result.candidate.prompt_version}` "
        f"gate={'PASS' if result.candidate.gate_passed else 'FAIL'}",
        "",
        "| Metric | Baseline | Candidate | Delta |",
        "| --- | --- | --- | --- |",
    ]
    baseline = result.baseline.metrics
    candidate = result.candidate.metrics
    rows = [
        ("schema_validity_rate", baseline.schema_validity_rate, candidate.schema_validity_rate),
        (
            "null_preservation_rate",
            baseline.null_preservation_rate,
            candidate.null_preservation_rate,
        ),
        ("work_mode_accuracy", baseline.work_mode_accuracy, candidate.work_mode_accuracy),
        (
            "english_level_accuracy",
            baseline.english_level_accuracy,
            candidate.english_level_accuracy,
        ),
        ("seniority_accuracy", baseline.seniority_accuracy, candidate.seniority_accuracy),
        ("salary_accuracy", baseline.salary_accuracy, candidate.salary_accuracy),
        ("tech_stack_f1", baseline.tech_stack_f1, candidate.tech_stack_f1),
        ("judge_pass_rate", baseline.judge_pass_rate, candidate.judge_pass_rate),
    ]
    for name, left, right in rows:
        delta = result.deltas.get(name, right - left)
        lines.append(f"| {name} | {left:.3f} | {right:.3f} | {delta:+.3f} |")
    return "\n".join(lines) + "\n"
