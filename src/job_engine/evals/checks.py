"""Deterministic code checks for extracted job cards."""

from __future__ import annotations

from decimal import Decimal

from job_engine.domain.job_card import JobCard, JobCardDraft
from job_engine.evals.models import FieldCheckResult, GoldenExample, MetricSnapshot
from job_engine.extract.filters import evaluate_job_with_card
from job_engine.filters.engine import HardFilterEngine

NULLABLE_FIELDS: tuple[str, ...] = (
    "seniority",
    "work_mode",
    "english_level",
    "years_experience_min",
    "salary_min",
    "salary_max",
    "salary_currency",
    "salary_period",
    "company_size_max_hint",
)


def _normalize_stack(values: list[str]) -> set[str]:
    return {item.strip().lower() for item in values if item.strip()}


def stack_f1(expected: list[str], predicted: list[str]) -> float:
    """Return token-level F1 for required technologies."""
    expected_set = _normalize_stack(expected)
    predicted_set = _normalize_stack(predicted)
    if not expected_set and not predicted_set:
        return 1.0
    if not expected_set or not predicted_set:
        return 0.0
    overlap = len(expected_set & predicted_set)
    precision = overlap / len(predicted_set)
    recall = overlap / len(expected_set)
    if precision + recall == 0:
        return 0.0
    return 2 * precision * recall / (precision + recall)


def stack_jaccard(expected: list[str], predicted: list[str]) -> float:
    """Return Jaccard similarity for required technologies."""
    expected_set = _normalize_stack(expected)
    predicted_set = _normalize_stack(predicted)
    if not expected_set and not predicted_set:
        return 1.0
    union = expected_set | predicted_set
    if not union:
        return 1.0
    return len(expected_set & predicted_set) / len(union)


def _salary_matches(expected: JobCardDraft, predicted: JobCardDraft) -> bool:
    return (
        expected.salary_min == predicted.salary_min
        and expected.salary_max == predicted.salary_max
        and expected.salary_currency == predicted.salary_currency
        and expected.salary_period == predicted.salary_period
    )


def _null_preservation(expected: JobCardDraft, predicted: JobCardDraft) -> tuple[int, int]:
    total = 0
    preserved = 0
    expected_dump = expected.model_dump()
    predicted_dump = predicted.model_dump()
    for field in NULLABLE_FIELDS:
        if expected_dump[field] is None:
            total += 1
            if predicted_dump[field] is None:
                preserved += 1
    return total, preserved


def _failure_categories(
    expected: JobCardDraft,
    predicted: JobCardDraft,
    *,
    work_mode_match: bool,
    english_match: bool,
    seniority_match: bool,
    salary_applicable: bool,
    salary_match: bool,
    stack_score: float,
    null_total: int,
    null_preserved: int,
) -> list[str]:
    categories: list[str] = []
    if null_preserved < null_total:
        categories.append("hallucinated_field")
    if expected.english_level is not None and predicted.english_level is None:
        categories.append("missed_english_level")
    elif not english_match:
        categories.append("wrong_english_level")
    if not work_mode_match:
        categories.append("wrong_work_mode")
    if not seniority_match:
        categories.append("wrong_seniority")
    if salary_applicable and not salary_match:
        categories.append("wrong_salary")
    if stack_score < 1.0:
        categories.append("stack_recall_drop")
    return categories


def check_card(
    example: GoldenExample,
    predicted: JobCard | JobCardDraft | None,
    *,
    filter_engine: HardFilterEngine,
    schema_valid: bool,
) -> FieldCheckResult:
    """Score one prediction against the golden card and hard-filter label."""
    if predicted is None or not schema_valid:
        return FieldCheckResult(
            example_id=example.id,
            schema_valid=False,
            null_fields_total=sum(
                1 for field in NULLABLE_FIELDS if example.expected_card.model_dump()[field] is None
            ),
            null_fields_preserved=0,
            work_mode_match=False,
            english_level_match=False,
            seniority_match=False,
            salary_applicable=example.expected_card.salary_min is not None,
            salary_match=False,
            tech_stack_f1=0.0,
            tech_stack_jaccard=0.0,
            hard_filter_match=False,
            failure_categories=["schema_error"],
        )

    predicted_draft = (
        JobCardDraft.model_validate(
            predicted.model_dump(include=set(JobCardDraft.model_fields)),
        )
        if isinstance(predicted, JobCard)
        else predicted
    )
    expected = example.expected_card
    null_total, null_preserved = _null_preservation(expected, predicted_draft)
    work_mode_match = expected.work_mode == predicted_draft.work_mode
    english_match = expected.english_level == predicted_draft.english_level
    seniority_match = expected.seniority == predicted_draft.seniority
    salary_applicable = expected.salary_min is not None or expected.salary_max is not None
    salary_match = _salary_matches(expected, predicted_draft) if salary_applicable else True
    f1 = stack_f1(expected.tech_stack_required, predicted_draft.tech_stack_required)
    jaccard = stack_jaccard(expected.tech_stack_required, predicted_draft.tech_stack_required)
    hard_filter_match = True
    if isinstance(predicted, JobCard):
        outcome = evaluate_job_with_card(filter_engine, example.posting, predicted)
        hard_filter_match = outcome.passed is example.expected_hard_filter_pass
    categories = _failure_categories(
        expected,
        predicted_draft,
        work_mode_match=work_mode_match,
        english_match=english_match,
        seniority_match=seniority_match,
        salary_applicable=salary_applicable,
        salary_match=salary_match,
        stack_score=f1,
        null_total=null_total,
        null_preserved=null_preserved,
    )
    if not hard_filter_match:
        categories.append("hard_filter_mismatch")
    return FieldCheckResult(
        example_id=example.id,
        schema_valid=True,
        null_fields_total=null_total,
        null_fields_preserved=null_preserved,
        work_mode_match=work_mode_match,
        english_level_match=english_match,
        seniority_match=seniority_match,
        salary_applicable=salary_applicable,
        salary_match=salary_match,
        tech_stack_f1=f1,
        tech_stack_jaccard=jaccard,
        hard_filter_match=hard_filter_match,
        failure_categories=categories,
    )


def _rate(matches: int, total: int) -> float:
    if total == 0:
        return 1.0
    return matches / total


def aggregate_checks(
    results: list[FieldCheckResult],
    *,
    judge_passes: int,
    p95_latency_ms: float,
    total_cost_usd: Decimal,
    extraction_calls: int,
    judge_calls: int,
) -> MetricSnapshot:
    """Roll per-example checks into suite-level rates."""
    total = len(results)
    salary_rows = [row for row in results if row.salary_applicable]
    null_total = sum(row.null_fields_total for row in results)
    null_preserved = sum(row.null_fields_preserved for row in results)
    return MetricSnapshot(
        schema_validity_rate=_rate(sum(1 for row in results if row.schema_valid), total),
        null_preservation_rate=_rate(null_preserved, null_total),
        work_mode_accuracy=_rate(sum(1 for row in results if row.work_mode_match), total),
        english_level_accuracy=_rate(sum(1 for row in results if row.english_level_match), total),
        seniority_accuracy=_rate(sum(1 for row in results if row.seniority_match), total),
        salary_accuracy=_rate(sum(1 for row in salary_rows if row.salary_match), len(salary_rows)),
        tech_stack_f1=(sum(row.tech_stack_f1 for row in results) / total) if total else 1.0,
        tech_stack_jaccard=(
            (sum(row.tech_stack_jaccard for row in results) / total) if total else 1.0
        ),
        hard_filter_accuracy=_rate(sum(1 for row in results if row.hard_filter_match), total),
        judge_pass_rate=_rate(judge_passes, total),
        p95_latency_ms=p95_latency_ms,
        total_cost_usd=total_cost_usd,
        extraction_calls=extraction_calls,
        judge_calls=judge_calls,
    )
