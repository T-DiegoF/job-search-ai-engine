"""Calibrate posting confidence from filters, extraction, triage, RAG, and security."""

from __future__ import annotations

from collections.abc import Sequence

from job_engine.applications.models import ApplicationPackage
from job_engine.domain.job_card import JobCard
from job_engine.finetune.models import ClassificationResult
from job_engine.product.models import (
    ConfidenceAssessment,
    ConfidenceLevel,
    RecommendedAction,
)
from job_engine.security.models import SecurityFinding

_HIGH_SCORE = 0.80
_MEDIUM_SCORE = 0.50
_COMPLETE_FLOOR = 0.60
_CITATION_FLOOR = 0.99
_CLASSIFIER_FLOOR = 0.62
_CARD_FIELDS = (
    "seniority",
    "work_mode",
    "english_level",
    "tech_stack_required",
    "years_experience_min",
)
_SEVERE = frozenset({"high", "critical"})


def extraction_completeness(card: JobCard | None) -> float:
    """Return the share of decision-critical JobCard fields that are present."""
    if card is None:
        return 0.0
    present = 0
    if card.seniority is not None:
        present += 1
    if card.work_mode is not None:
        present += 1
    if card.english_level is not None:
        present += 1
    if card.tech_stack_required:
        present += 1
    if card.years_experience_min is not None:
        present += 1
    return present / len(_CARD_FIELDS)


def citation_coverage(package: ApplicationPackage | None) -> float | None:
    """Return the share of generated lines whose citations exist in retrieved chunks."""
    if package is None:
        return None
    lines = package.cited_lines()
    if not lines:
        return 0.0
    known = {chunk.source_id for chunk in package.retrieved_chunks}
    covered = sum(1 for line in lines if line.citations and set(line.citations) <= known)
    return covered / len(lines)


def assess_confidence(
    *,
    job_id: str,
    passed_filters: bool,
    rejection_reasons: Sequence[str],
    card: JobCard | None,
    classification: ClassificationResult | None,
    citation_coverage_value: float | None,
    security_findings: Sequence[SecurityFinding],
) -> ConfidenceAssessment:
    """Combine hard filters, extraction, triage, grounding, and security into one badge."""
    completeness = extraction_completeness(card)
    classifier_confidence = None if classification is None else classification.confidence
    finding_count = len(security_findings)
    reasons: list[str] = []
    score = _score(
        passed_filters=passed_filters,
        completeness=completeness,
        classifier_confidence=classifier_confidence,
        citation_coverage_value=citation_coverage_value,
        finding_count=finding_count,
        reasons=reasons,
        rejection_reasons=rejection_reasons,
        classification=classification,
        security_findings=security_findings,
        card=card,
    )
    level, action = _decide(
        score=score,
        passed_filters=passed_filters,
        completeness=completeness,
        classification=classification,
        citation_coverage_value=citation_coverage_value,
        security_findings=security_findings,
        card=card,
    )
    return ConfidenceAssessment(
        job_id=job_id,
        level=level,
        score=round(score, 4),
        reasons=reasons,
        recommended_action=action,
        passed_filters=passed_filters,
        extraction_completeness=round(completeness, 4),
        classifier_confidence=classifier_confidence,
        citation_coverage=citation_coverage_value,
        security_finding_count=finding_count,
    )


def _score(
    *,
    passed_filters: bool,
    completeness: float,
    classifier_confidence: float | None,
    citation_coverage_value: float | None,
    finding_count: int,
    reasons: list[str],
    rejection_reasons: Sequence[str],
    classification: ClassificationResult | None,
    security_findings: Sequence[SecurityFinding],
    card: JobCard | None,
) -> float:
    filter_part = 0.30 if passed_filters else 0.0
    complete_part = 0.20 * completeness
    classifier_part = 0.20 * (classifier_confidence if classifier_confidence is not None else 0.40)
    citation_part = 0.20 * (
        citation_coverage_value if citation_coverage_value is not None else 0.50
    )
    security_part = 0.10 if finding_count == 0 else 0.0
    if passed_filters:
        reasons.append("Hard filters passed for English, remote eligibility, size, and freshness.")
    else:
        joined = ", ".join(rejection_reasons) or "unspecified"
        reasons.append(f"Hard filters rejected the posting: {joined}.")
    if card is None:
        reasons.append("No extracted JobCard is stored yet.")
    elif completeness < _COMPLETE_FLOOR:
        reasons.append("Extracted card is missing seniority, English, stack, or experience.")
    else:
        reasons.append("Extracted card covers the decision-critical fields.")
    if classification is None:
        reasons.append("Distilled triage has not scored this posting.")
    else:
        reasons.append(
            f"Distilled triage labeled {classification.label} "
            f"at confidence {classification.confidence:.3f}."
        )
        if classification.escalate:
            reasons.append(classification.escalation_reason or "Classifier asked to escalate.")
    if citation_coverage_value is None:
        reasons.append("No grounded application draft is available to measure citations.")
    elif citation_coverage_value < _CITATION_FLOOR:
        reasons.append("Some generated lines lack retrieved-source citations.")
    else:
        reasons.append("Every generated line cites a retrieved experience source.")
    if security_findings:
        kinds = ", ".join(sorted({item.kind for item in security_findings}))
        reasons.append(f"Security sanitizer raised findings: {kinds}.")
    else:
        reasons.append("Security sanitizer found no injection or leak markers.")
    total = filter_part + complete_part + classifier_part + citation_part + security_part
    return min(1.0, max(0.0, total))


def _decide(
    *,
    score: float,
    passed_filters: bool,
    completeness: float,
    classification: ClassificationResult | None,
    citation_coverage_value: float | None,
    security_findings: Sequence[SecurityFinding],
    card: JobCard | None,
) -> tuple[ConfidenceLevel, RecommendedAction]:
    if any(item.severity in _SEVERE for item in security_findings):
        return "low", "reject"
    if not passed_filters:
        return "low", "reject"
    if _should_escalate(card, completeness, classification, citation_coverage_value):
        return "medium" if score >= _MEDIUM_SCORE else "low", "escalate_frontier"
    if score >= _HIGH_SCORE and completeness >= _COMPLETE_FLOOR:
        return "high", "auto_shortlist"
    if score >= _MEDIUM_SCORE:
        return "medium", "human_review"
    return "low", "human_review"


def _should_escalate(
    card: JobCard | None,
    completeness: float,
    classification: ClassificationResult | None,
    citation_coverage_value: float | None,
) -> bool:
    if card is None or completeness < 0.40:
        return True
    if classification is not None and classification.escalate:
        return True
    if classification is not None and classification.confidence < _CLASSIFIER_FLOOR:
        return True
    return citation_coverage_value is not None and citation_coverage_value < 0.50
