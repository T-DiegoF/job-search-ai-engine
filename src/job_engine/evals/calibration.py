"""Human calibration metrics for the binary LLM judge."""

from __future__ import annotations

import math

from job_engine.evals.models import CalibrationMetrics, ConfusionMatrix, JudgeLabel


def _safe_div(numerator: float, denominator: float) -> float:
    if denominator == 0:
        return 0.0
    return numerator / denominator


def confusion_matrix(
    human_labels: list[JudgeLabel],
    judge_labels: list[JudgeLabel],
) -> ConfusionMatrix:
    """Count agreements. Positive class is a pass, matching TPR-on-passes."""
    if len(human_labels) != len(judge_labels):
        raise ValueError("human and judge label lists must be the same length")
    matrix = ConfusionMatrix()
    for human, judge in zip(human_labels, judge_labels, strict=True):
        if human == "pass" and judge == "pass":
            matrix.true_pass += 1
        elif human == "pass" and judge == "fail":
            matrix.false_fail += 1
        elif human == "fail" and judge == "pass":
            matrix.false_pass += 1
        else:
            matrix.true_fail += 1
    return matrix


def cohens_kappa(matrix: ConfusionMatrix) -> float:
    """Compute Cohen's kappa for two binary raters."""
    total = matrix.total
    if total == 0:
        return 0.0
    observed = (matrix.true_pass + matrix.true_fail) / total
    human_pass = (matrix.true_pass + matrix.false_fail) / total
    human_fail = (matrix.false_pass + matrix.true_fail) / total
    judge_pass = (matrix.true_pass + matrix.false_pass) / total
    judge_fail = (matrix.false_fail + matrix.true_fail) / total
    expected = human_pass * judge_pass + human_fail * judge_fail
    if math.isclose(expected, 1.0):
        return 1.0 if math.isclose(observed, 1.0) else 0.0
    return (observed - expected) / (1.0 - expected)


def calibration_metrics(
    human_labels: list[JudgeLabel],
    judge_labels: list[JudgeLabel],
) -> CalibrationMetrics:
    """Return TPR/TNR, precision, F1, confusion matrix, and Cohen's kappa."""
    matrix = confusion_matrix(human_labels, judge_labels)
    tpr = _safe_div(matrix.true_pass, matrix.true_pass + matrix.false_fail)
    tnr = _safe_div(matrix.true_fail, matrix.true_fail + matrix.false_pass)
    precision = _safe_div(matrix.true_pass, matrix.true_pass + matrix.false_pass)
    f1 = _safe_div(2 * precision * tpr, precision + tpr)
    return CalibrationMetrics(
        n=matrix.total,
        tpr=tpr,
        tnr=tnr,
        precision=precision,
        f1=f1,
        cohens_kappa=cohens_kappa(matrix),
        confusion_matrix=matrix,
    )
