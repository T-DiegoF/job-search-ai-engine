"""Generate, store, and record human decisions for application packages."""

from __future__ import annotations

from job_engine.applications.generator import ApplicationPackageGenerator
from job_engine.applications.models import ApplicationPackage, ApprovalDecision
from job_engine.db.applications import ApplicationRepository
from job_engine.db.cards import JobCardRepository
from job_engine.db.repository import JobRepository
from job_engine.domain.job_card import JobCard, make_job_posting_id
from job_engine.domain.models import JobPosting
from job_engine.domain.text import utcnow
from job_engine.extract.pipeline import JobCardExtractor
from job_engine.rag.pipeline import RagPipeline


class ApplicationNotFoundError(Exception):
    """Raised when an application identifier is unknown."""


class JobNotFoundError(Exception):
    """Raised when a job identifier is unknown."""


class ApplicationDecisionError(Exception):
    """Raised when a package cannot accept a new human decision."""


class ApplicationService:
    """Human-in-the-loop application workflow. Packages are never sent."""

    def __init__(
        self,
        jobs: JobRepository,
        cards: JobCardRepository,
        applications: ApplicationRepository,
        rag: RagPipeline,
        generator: ApplicationPackageGenerator,
        extractor: JobCardExtractor,
    ) -> None:
        self._jobs = jobs
        self._cards = cards
        self._applications = applications
        self._rag = rag
        self._generator = generator
        self._extractor = extractor

    async def generate_for_job(
        self,
        job_id: str,
        *,
        prompt_version: str | None = None,
        model: str | None = None,
        budget_tokens: int | None = None,
    ) -> ApplicationPackage:
        """Generate and store a pending-review package for one job."""
        job = await self._require_job(job_id)
        card = await self._card_for(job)
        context = await self._rag.build_context(card, budget_tokens=budget_tokens)
        package = await self._generator.generate(
            card,
            context,
            company_name=job.company_name,
            prompt_version=prompt_version,
            model=model,
        )
        return await self._applications.upsert(package)

    async def store(self, package: ApplicationPackage) -> ApplicationPackage:
        """Persist a package restored from a CLI snapshot."""
        return await self._applications.upsert(package)

    async def list_packages(self, *, limit: int = 50) -> list[ApplicationPackage]:
        """Return stored packages newest first."""
        return await self._applications.list_packages(limit=limit)

    async def get_package(self, application_id: str) -> ApplicationPackage:
        """Return one stored package or raise."""
        package = await self._applications.get(application_id)
        if package is None:
            raise ApplicationNotFoundError(application_id)
        return package

    async def decide(
        self,
        application_id: str,
        *,
        decision: ApprovalDecision,
        note: str | None = None,
    ) -> ApplicationPackage:
        """Record approve or reject. This method never sends the package."""
        package = await self.get_package(application_id)
        if package.status != "pending_review":
            raise ApplicationDecisionError(
                f"Application {application_id} is already {package.status}"
            )
        status = "approved" if decision == "approve" else "rejected"
        updated = package.model_copy(
            update={
                "status": status,
                "human_note": note.strip() if note and note.strip() else None,
                "decided_at": utcnow(),
            }
        )
        return await self._applications.upsert(updated)

    async def _require_job(self, job_id: str) -> JobPosting:
        job = await self._jobs.get_by_public_id(job_id)
        if job is None:
            raise JobNotFoundError(job_id)
        return job

    async def _card_for(self, job: JobPosting) -> JobCard:
        posting_id = make_job_posting_id(job.source, job.external_id)
        card = await self._cards.get(posting_id)
        if card is not None:
            return card
        extracted = await self._extractor.extract(job)
        await self._cards.upsert(extracted.card)
        return extracted.card
