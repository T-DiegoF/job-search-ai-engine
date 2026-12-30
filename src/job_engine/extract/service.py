"""Batch extraction over stored postings, with optional hard-filter re-evaluation."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field

from job_engine.db.cards import JobCardRepository
from job_engine.db.repository import JobListFilters, JobRepository
from job_engine.domain.job_card import JobCard, make_job_posting_id
from job_engine.domain.models import FilterResult, JobPosting
from job_engine.extract.errors import StructuredExtractionError
from job_engine.extract.filters import evaluate_job_with_card
from job_engine.extract.pipeline import JobCardExtractor
from job_engine.filters.engine import HardFilterEngine
from job_engine.logging import get_logger

logger = get_logger(__name__)


class ExtractionFailure(BaseModel):
    """One posting that could not be extracted after repair retries."""

    model_config = ConfigDict(extra="forbid")

    job_posting_id: str
    message: str
    last_errors: str


class ExtractedCardResult(BaseModel):
    """Stored card plus optional hard-filter outcome."""

    model_config = ConfigDict(extra="forbid")

    card: JobCard
    passed_filters: bool | None = None
    rejection_reasons: list[str] = Field(default_factory=list)


class ExtractRunReport(BaseModel):
    """Summary of one extraction pass over ingested jobs."""

    model_config = ConfigDict(extra="forbid")

    attempted: int = 0
    extracted: int = 0
    failed: int = 0
    prompt_version: str
    model: str
    results: list[ExtractedCardResult] = Field(default_factory=list)
    errors: list[ExtractionFailure] = Field(default_factory=list)


class ExtractionService:
    """Extract, persist, and optionally re-filter every stored posting."""

    def __init__(
        self,
        extractor: JobCardExtractor,
        jobs: JobRepository,
        cards: JobCardRepository,
        *,
        filter_engine: HardFilterEngine | None = None,
    ) -> None:
        self._extractor = extractor
        self._jobs = jobs
        self._cards = cards
        self._filter_engine = filter_engine

    async def run(
        self,
        *,
        prompt_version: str,
        model: str,
        apply_filters: bool = False,
        limit: int = 500,
    ) -> ExtractRunReport:
        postings = await self._jobs.list_jobs(JobListFilters(limit=limit, offset=0))
        report = ExtractRunReport(prompt_version=prompt_version, model=model)
        for job in postings:
            report.attempted += 1
            await self._extract_one(job, report, prompt_version, model, apply_filters)
        logger.info(
            "extraction_completed",
            attempted=report.attempted,
            extracted=report.extracted,
            failed=report.failed,
            prompt_version=prompt_version,
        )
        return report

    async def extract_posting(
        self,
        job: JobPosting,
        *,
        prompt_version: str,
        model: str,
        apply_filters: bool = False,
    ) -> ExtractedCardResult:
        result = await self._extractor.extract(job, prompt_version=prompt_version, model=model)
        await self._cards.upsert(result.card)
        return self._with_filters(job, result.card, apply_filters)

    async def _extract_one(
        self,
        job: JobPosting,
        report: ExtractRunReport,
        prompt_version: str,
        model: str,
        apply_filters: bool,
    ) -> None:
        posting_id = make_job_posting_id(job.source, job.external_id)
        try:
            stored = await self.extract_posting(
                job,
                prompt_version=prompt_version,
                model=model,
                apply_filters=apply_filters,
            )
        except StructuredExtractionError as exc:
            report.failed += 1
            report.errors.append(
                ExtractionFailure(
                    job_posting_id=posting_id,
                    message=str(exc),
                    last_errors=exc.last_errors,
                )
            )
            return
        report.extracted += 1
        report.results.append(stored)

    def _with_filters(
        self,
        job: JobPosting,
        card: JobCard,
        apply_filters: bool,
    ) -> ExtractedCardResult:
        if not apply_filters or self._filter_engine is None:
            return ExtractedCardResult(card=card)
        outcome: FilterResult = evaluate_job_with_card(self._filter_engine, job, card)
        return ExtractedCardResult(
            card=card,
            passed_filters=outcome.passed,
            rejection_reasons=outcome.rejection_reasons,
        )
