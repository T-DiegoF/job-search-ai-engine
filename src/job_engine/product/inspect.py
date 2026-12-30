"""Gather live job, card, triage, citation, and security inputs for a confidence badge."""

from __future__ import annotations

from job_engine.applications.service import ApplicationService
from job_engine.db.cards import JobCardRepository
from job_engine.db.repository import JobRepository
from job_engine.domain.job_card import make_job_posting_id
from job_engine.extract.filters import evaluate_job_with_card
from job_engine.filters.engine import HardFilterEngine
from job_engine.finetune.benchmark import get_triage_runtime
from job_engine.product.models import ConfidenceAssessment
from job_engine.product.uncertainty import assess_confidence, citation_coverage
from job_engine.security.sanitizer import sanitize_untrusted_text


class JobNotFoundForConfidence(Exception):
    """Raised when a confidence lookup targets an unknown posting."""


async def assess_stored_job(
    job_id: str,
    *,
    jobs: JobRepository,
    cards: JobCardRepository,
    applications: ApplicationService,
    filter_engine: HardFilterEngine,
) -> ConfidenceAssessment:
    """Compute a ConfidenceAssessment for one stored posting."""
    job = await jobs.get_by_public_id(job_id)
    if job is None:
        raise JobNotFoundForConfidence(job_id)
    public_id = make_job_posting_id(job.source, job.external_id)
    card = await cards.get(public_id)
    if card is None:
        outcome = filter_engine.evaluate(job)
    else:
        outcome = evaluate_job_with_card(filter_engine, job, card)
    classifier, _bundle = get_triage_runtime().ensure_trained()
    classification = classifier.classify_posting(job)
    packages = await applications.list_packages(limit=200)
    package = next((item for item in packages if item.job_posting_id == public_id), None)
    findings = sanitize_untrusted_text(job.description_raw).findings
    return assess_confidence(
        job_id=public_id,
        passed_filters=outcome.passed,
        rejection_reasons=outcome.rejection_reasons,
        card=card,
        classification=classification,
        citation_coverage_value=citation_coverage(package),
        security_findings=findings,
    )
