"""Reproducible fictional demo seeder that runs the full offline showcase."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from job_engine.agents.factory import build_research_client
from job_engine.agents.service import CompanyResearchService
from job_engine.applications.generator import ApplicationPackageGenerator
from job_engine.applications.service import ApplicationService
from job_engine.config import Settings
from job_engine.db.applications_memory import InMemoryApplicationRepository
from job_engine.db.cards import JobCardRepository
from job_engine.db.cards_memory import InMemoryJobCardRepository
from job_engine.db.memory import InMemoryJobRepository
from job_engine.db.repository import JobRepository
from job_engine.db.research_memory import InMemoryCompanyResearchRepository
from job_engine.db.telemetry_memory import InMemoryTelemetryRepository
from job_engine.domain.job_card import make_job_posting_id
from job_engine.domain.models import JobPosting
from job_engine.evals.redteam import run_redteam_eval
from job_engine.extract.pipeline import JobCardExtractor
from job_engine.extract.service import ExtractionService
from job_engine.filters.engine import HardFilterEngine, default_profile
from job_engine.finetune.benchmark import run_finetune_benchmark
from job_engine.llm.client import InstrumentedLLMClient
from job_engine.ops.soak import run_soak
from job_engine.product.fixtures import demo_postings
from job_engine.product.inspect import assess_stored_job
from job_engine.product.models import DEMO_LABEL, DemoJobPreview, DemoSummary
from job_engine.prompts.registry import default_prompt_registry
from job_engine.rag.pipeline import RagPipeline
from job_engine.search.embeddings import EmbeddingProvider
from job_engine.search.factory import build_embedding_provider, build_search_index
from job_engine.search.models import RankedJobResult
from job_engine.search.service import SearchService

_TOP_K = 5
_DRAFT_LIMIT = 2
_RESEARCH_LIMIT = 2


@dataclass
class DemoWorkspace:
    """Live stores and services used by POST /demo/seed and the demo CLI."""

    settings: Settings
    jobs: JobRepository
    cards: JobCardRepository
    search: SearchService
    applications: ApplicationService
    research: CompanyResearchService
    extractor: JobCardExtractor
    filter_engine: HardFilterEngine


async def seed_demo_workspace(workspace: DemoWorkspace) -> DemoSummary:
    """Populate a workspace with fictional data and run the offline showcase."""
    postings = demo_postings()
    await workspace.jobs.upsert_many(postings)
    extracted = await _extract(workspace)
    ranked = await workspace.search.ranked_search(
        mode="hybrid",
        top_k=_TOP_K,
        apply_hard_filters=False,
        rerank=True,
    )
    passed, rejected = _filter_counts(workspace, postings)
    researched = await _research_top(workspace, ranked)
    drafted = await _draft_top(workspace, ranked)
    previews = await _previews(workspace, ranked)
    redteam = await run_redteam_eval()
    soak = await run_soak(days=14)
    finetune = await run_finetune_benchmark(settings=workspace.settings)
    cascade = next(row for row in finetune.strategies if row.strategy == "hybrid_cascade")
    classifier = next(
        row for row in finetune.strategies if row.strategy == "small_tuned_classifier"
    )
    pending = await workspace.applications.list_packages(limit=50)
    pending_review = sum(1 for item in pending if item.status == "pending_review")
    return DemoSummary(
        label=DEMO_LABEL,
        jobs_ingested=len(postings),
        jobs_passed_filters=passed,
        jobs_rejected_filters=rejected,
        cards_extracted=extracted,
        ranked_jobs=previews,
        companies_researched=researched,
        applications_drafted=drafted,
        pending_review=pending_review,
        sent=False,
        redteam_attacks_blocked=redteam.attacks_blocked,
        redteam_gate_passed=redteam.gate_passed,
        soak_days_succeeded=soak.days_succeeded,
        soak_cost_per_application_usd=str(soak.cost_per_application_usd),
        finetune_cascade_accuracy=cascade.accuracy,
        finetune_classifier_size=classifier.model_size,
        next_steps=[
            "Open /ui and click Load Fictional Demo if the dashboard is empty.",
            "Review confidence badges, citations, and pending drafts.",
            "Approve or reject a draft. The system never sends.",
            "Leave Helpful / Not helpful feedback for later filter or prompt changes.",
        ],
    )


async def build_offline_demo_workspace(
    settings: Settings,
) -> tuple[DemoWorkspace, InstrumentedLLMClient, EmbeddingProvider]:
    """Construct an in-memory workspace for the one-command CLI demo."""
    jobs = InMemoryJobRepository()
    cards = InMemoryJobCardRepository()
    telemetry = InMemoryTelemetryRepository()
    embedder = build_embedding_provider(settings)
    search = SearchService(
        jobs,
        embedder,
        build_search_index(settings, embedder),
        filter_engine=HardFilterEngine(default_profile(settings)),
    )
    client = build_research_client(settings, telemetry, mode="fixture")
    rag = RagPipeline(embedder, budget_tokens=settings.context_budget_tokens)
    await rag.prepare()
    extractor = JobCardExtractor(
        client,
        default_prompt_registry(),
        default_model=settings.llm_default_model,
        max_repair_retries=settings.extraction_max_repair_retries,
    )
    generator = ApplicationPackageGenerator(
        client,
        default_prompt_registry(),
        rag.knowledge_base,
        default_model=settings.llm_default_model,
    )
    applications = ApplicationService(
        jobs,
        cards,
        InMemoryApplicationRepository(),
        rag,
        generator,
        extractor,
    )
    research = CompanyResearchService(
        settings,
        client,
        InMemoryCompanyResearchRepository(),
    )
    workspace = DemoWorkspace(
        settings=settings,
        jobs=jobs,
        cards=cards,
        search=search,
        applications=applications,
        research=research,
        extractor=extractor,
        filter_engine=HardFilterEngine(default_profile(settings)),
    )
    return workspace, client, embedder


def workspace_from_app_state(settings: Settings, state: Any) -> DemoWorkspace:
    """Bind the seeder to a running FastAPI app state."""
    extractor = JobCardExtractor(
        state.llm_client,
        default_prompt_registry(),
        default_model=settings.llm_default_model,
        max_repair_retries=settings.extraction_max_repair_retries,
    )
    return DemoWorkspace(
        settings=settings,
        jobs=state.repository,
        cards=state.cards,
        search=state.search,
        applications=state.applications_service,
        research=state.research_service,
        extractor=extractor,
        filter_engine=HardFilterEngine(default_profile(settings)),
    )


async def _extract(workspace: DemoWorkspace) -> int:
    service = ExtractionService(
        workspace.extractor,
        workspace.jobs,
        workspace.cards,
        filter_engine=workspace.filter_engine,
    )
    report = await service.run(
        prompt_version=workspace.settings.extraction_prompt_version,
        model=workspace.settings.llm_default_model,
        apply_filters=True,
    )
    return report.extracted


def _filter_counts(workspace: DemoWorkspace, postings: list[JobPosting]) -> tuple[int, int]:
    passed = 0
    rejected = 0
    for job in postings:
        result = workspace.filter_engine.evaluate(job)
        if result.passed:
            passed += 1
        else:
            rejected += 1
    return passed, rejected


async def _research_top(workspace: DemoWorkspace, ranked: list[RankedJobResult]) -> list[str]:
    names: list[str] = []
    seen: set[str] = set()
    for item in ranked:
        company = item.job.company_name
        if company in seen:
            continue
        seen.add(company)
        await workspace.research.research(company, source_mode="fixture")
        names.append(company)
        if len(names) >= _RESEARCH_LIMIT:
            break
    return names


async def _draft_top(workspace: DemoWorkspace, ranked: list[RankedJobResult]) -> int:
    drafted = 0
    for item in ranked:
        job_id = make_job_posting_id(item.job.source, item.job.external_id)
        stored = await workspace.jobs.get_by_public_id(job_id)
        if stored is None:
            continue
        outcome = workspace.filter_engine.evaluate(stored)
        if not outcome.passed:
            continue
        await workspace.applications.generate_for_job(
            job_id,
            model=workspace.settings.llm_default_model,
            budget_tokens=workspace.settings.context_budget_tokens,
        )
        drafted += 1
        if drafted >= _DRAFT_LIMIT:
            break
    return drafted


async def _previews(
    workspace: DemoWorkspace,
    ranked: list[RankedJobResult],
) -> list[DemoJobPreview]:
    previews: list[DemoJobPreview] = []
    for item in ranked:
        job_id = make_job_posting_id(item.job.source, item.job.external_id)
        confidence = await assess_stored_job(
            job_id,
            jobs=workspace.jobs,
            cards=workspace.cards,
            applications=workspace.applications,
            filter_engine=workspace.filter_engine,
        )
        outcome = workspace.filter_engine.evaluate(item.job)
        previews.append(
            DemoJobPreview(
                job_id=job_id,
                title=item.job.title,
                company_name=item.job.company_name,
                rank=item.rank,
                hybrid_score=item.hybrid_score,
                passed_filters=outcome.passed,
                fit_reasons=list(item.fit_reasons),
                gap_reasons=list(item.gap_reasons),
                confidence=confidence,
            )
        )
    return previews
