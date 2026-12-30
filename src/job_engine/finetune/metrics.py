"""Classification metrics and latency percentiles for the Module 12 benchmark."""

from __future__ import annotations

import math

from job_engine.finetune.models import TRIAGE_LABELS, ClassMetrics, TriageLabel


def accuracy(gold: list[TriageLabel], predicted: list[TriageLabel]) -> float:
    """Return exact-match accuracy."""
    if not gold:
        return 0.0
    hits = sum(1 for left, right in zip(gold, predicted, strict=True) if left == right)
    return hits / len(gold)


def per_class_metrics(
    gold: list[TriageLabel],
    predicted: list[TriageLabel],
) -> list[ClassMetrics]:
    """Return precision, recall, and support for every triage label."""
    rows: list[ClassMetrics] = []
    for label in TRIAGE_LABELS:
        precision, recall, support = _precision_recall_support(gold, predicted, label)
        rows.append(ClassMetrics(label=label, precision=precision, recall=recall, support=support))
    return rows


def macro_f1(gold: list[TriageLabel], predicted: list[TriageLabel]) -> float:
    """Unweighted mean of per-class F1 scores."""
    scores = [_f1(row.precision, row.recall) for row in per_class_metrics(gold, predicted)]
    return sum(scores) / len(scores)


def macro_precision(gold: list[TriageLabel], predicted: list[TriageLabel]) -> float:
    """Unweighted mean of per-class precision."""
    rows = per_class_metrics(gold, predicted)
    return sum(row.precision for row in rows) / len(rows)


def macro_recall(gold: list[TriageLabel], predicted: list[TriageLabel]) -> float:
    """Unweighted mean of per-class recall."""
    rows = per_class_metrics(gold, predicted)
    return sum(row.recall for row in rows) / len(rows)


def reject_recall(gold: list[TriageLabel], predicted: list[TriageLabel]) -> float:
    """Recall of the reject_hard_filter class."""
    _, recall, _ = _precision_recall_support(gold, predicted, "reject_hard_filter")
    return recall


def percentile(values: list[float], quantile: float) -> float:
    """Linear-interpolated percentile for a non-empty latency sample."""
    if not values:
        return 0.0
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    rank = (len(ordered) - 1) * quantile
    low = math.floor(rank)
    high = math.ceil(rank)
    if low == high:
        return ordered[low]
    weight = rank - low
    return ordered[low] * (1.0 - weight) + ordered[high] * weight


def _precision_recall_support(
    gold: list[TriageLabel],
    predicted: list[TriageLabel],
    label: TriageLabel,
) -> tuple[float, float, int]:
    true_positive = sum(
        1 for left, right in zip(gold, predicted, strict=True) if left == label and right == label
    )
    predicted_positive = sum(1 for item in predicted if item == label)
    support = sum(1 for item in gold if item == label)
    precision = 0.0 if predicted_positive == 0 else true_positive / predicted_positive
    recall = 0.0 if support == 0 else true_positive / support
    return precision, recall, support


def _f1(precision: float, recall: float) -> float:
    if math.isclose(precision + recall, 0.0):
        return 0.0
    return 2.0 * precision * recall / (precision + recall)
