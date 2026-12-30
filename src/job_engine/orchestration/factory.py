"""Build a daily pipeline from settings and existing repositories."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import asyncpg

from job_engine.agents.factory import build_research_client
from job_engine.agents.service import CompanyResearchService
from job_engine.applications.generator import ApplicationPackageGenerator
from job_engine.applications.service import ApplicationService
from job_engine.config import Settings
from job_engine.db.applications import ApplicationRepository
from job_engine.db.applications_memory import InMemoryApplicationRepository
from job_engine.db.applications_postgres import PostgresApplicationRepository
from job_engine.db.cards import JobCardRepository
from job_engine.db.cards_memory import InMemoryJobCardRepository
from job_engine.db.cards_postgres import PostgresJobCardRepository
from job_engine.db.memory import InMemoryJobRepository
from job_engine.db.migrate import apply_migrations
from job_engine.db.postgres import PostgresJobRepository, create_pool
from job_engine.db.repository import JobRepository
from job_engine.db.research import CompanyResearchRepository
from job_engine.db.research_memory import InMemoryCompanyResearchRepository
from job_engine.db.research_postgres import PostgresCompanyResearchRepository
from job_engine.db.telemetry import TelemetryRepository
from job_engine.db.telemetry_memory import InMemoryTelemetryRepository
from job_engine.db.telemetry_postgres import PostgresTelemetryRepository
from job_engine.extract.pipeline import JobCardExtractor
from job_engine.filters.engine import HardFilterEngine, default_profile
from job_engine.llm.client import InstrumentedLLMClient
from job_engine.orchestration.checkpointer import Checkpointer
from job_engine.orchestration.checkpointer_file import FileCheckpointer
from job_engine.orchestration.checkpointer_memory import InMemoryCheckpointer
from job_engine.orchestration.checkpointer_postgres import PostgresCheckpointer
from job_engine.orchestration.context import PipelineContext
from job_engine.orchestration.daily_pipeline import DailyPipeline
from job_engine.orchestration.models import CrashPlan
from job_engine.orchestration.paths import confined_path, resolve_state_dir
from job_engine.orchestration.queue import InMemoryTaskQueue, PostgresTaskQueue, TaskQueue
from job_engine.orchestration.retry import StepRetryPolicy
from job_engine.prompts.registry import default_prompt_registry
from job_engine.rag.pipeline import RagPipeline
from job_engine.search.factory import build_embedding_provider, build_search_index
from job_engine.search.service import SearchService

DEFAULT_STATE_DIR = Path(".job_engine/daily")


@dataclass
class PipelineStores:
    """Repositories and runtime collaborators used to build a pipeline context."""

    jobs: JobRepository
    cards: JobCardRepository
    applications_repo: ApplicationRepository
    research_repo: CompanyResearchRepository
    telemetry: TelemetryRepository
    client: InstrumentedLLMClient
    pool: asyncpg.Pool | None
    checkpointer: Checkpointer
    crash_plan: CrashPlan
    retry_policy: StepRetryPolicy
    search: SearchService | None = None
    applications: ApplicationService | None = None
    research: CompanyResearchService | None = None
    rag: RagPipeline | None = None


async def build_memory_pipeline(
    settings: Settings,
    *,
    crash_plan: CrashPlan | None = None,
    retry_policy: StepRetryPolicy | None = None,
    checkpointer: Checkpointer | None = None,
    queue: TaskQueue | None = None,
) -> tuple[DailyPipeline, PipelineContext, InstrumentedLLMClient]:
    """Create an offline in-memory pipeline for tests and fixture CLI runs."""
    jobs: JobRepository = InMemoryJobRepository()
    cards: JobCardRepository = InMemoryJobCardRepository()
    applications_repo: ApplicationRepository = InMemoryApplicationRepository()
    research_repo: CompanyResearchRepository = InMemoryCompanyResearchRepository()
    telemetry: TelemetryRepository = InMemoryTelemetryRepository()
    client = _offline_client(settings, telemetry)
    ctx = await _context_from_parts(
        settings,
        PipelineStores(
            jobs=jobs,
            cards=cards,
            applications_repo=applications_repo,
            research_repo=research_repo,
            telemetry=telemetry,
            client=client,
            pool=None,
            checkpointer=checkpointer or InMemoryCheckpointer(),
            crash_plan=crash_plan or CrashPlan(),
            retry_policy=retry_policy or StepRetryPolicy(),
        ),
    )
    pipeline = DailyPipeline(ctx, queue or InMemoryTaskQueue())
    return pipeline, ctx, client


async def build_cli_pipeline(
    settings: Settings,
    *,
    dry_run: bool,
    crash_plan: CrashPlan | None = None,
    state_dir: Path | None = None,
) -> tuple[DailyPipeline, PipelineContext, InstrumentedLLMClient, asyncpg.Pool | None]:
    """Create the CLI pipeline using Postgres or a durable file checkpointer."""
    if dry_run or not settings.database_url:
        root = resolve_state_dir(state_dir or DEFAULT_STATE_DIR)
        pipeline, ctx, client = await build_memory_pipeline(
            settings,
            crash_plan=crash_plan,
            checkpointer=FileCheckpointer(confined_checkpoint_dir(root)),
        )
        return pipeline, ctx, client, None
    pool = await create_pool(settings.database_url)
    await apply_migrations(pool)
    jobs = PostgresJobRepository(pool)
    cards = PostgresJobCardRepository(pool)
    applications_repo = PostgresApplicationRepository(pool)
    research_repo = PostgresCompanyResearchRepository(pool)
    telemetry = PostgresTelemetryRepository(pool)
    extract_mode = (
        "fixture" if settings.llm_provider in {"mock", "offline"} else settings.llm_provider
    )
    client = build_research_client(settings, telemetry, mode=extract_mode)
    ctx = await _context_from_parts(
        settings,
        PipelineStores(
            jobs=jobs,
            cards=cards,
            applications_repo=applications_repo,
            research_repo=research_repo,
            telemetry=telemetry,
            client=client,
            pool=pool,
            checkpointer=PostgresCheckpointer(pool),
            crash_plan=crash_plan or CrashPlan(),
            retry_policy=StepRetryPolicy(),
        ),
    )
    return DailyPipeline(ctx, PostgresTaskQueue(pool)), ctx, client, pool


async def pipeline_from_app_state(
    settings: Settings,
    state: object,
    *,
    crash_plan: CrashPlan | None = None,
) -> DailyPipeline:
    """Build a request-scoped pipeline from FastAPI application state."""
    ctx = await _context_from_parts(
        settings,
        PipelineStores(
            jobs=state.repository,  # type: ignore[attr-defined]
            cards=state.cards,  # type: ignore[attr-defined]
            applications_repo=state.applications,  # type: ignore[attr-defined]
            research_repo=state.research,  # type: ignore[attr-defined]
            telemetry=state.telemetry,  # type: ignore[attr-defined]
            client=state.llm_client,  # type: ignore[attr-defined]
            pool=getattr(state, "pool", None),
            checkpointer=state.checkpointer,  # type: ignore[attr-defined]
            crash_plan=crash_plan or CrashPlan(),
            retry_policy=StepRetryPolicy(),
            search=state.search,  # type: ignore[attr-defined]
            applications=state.applications_service,  # type: ignore[attr-defined]
            research=state.research_service,  # type: ignore[attr-defined]
            rag=state.rag,  # type: ignore[attr-defined]
        ),
    )
    queue: TaskQueue = getattr(state, "task_queue", None) or InMemoryTaskQueue()
    return DailyPipeline(ctx, queue)


def _offline_client(settings: Settings, telemetry: TelemetryRepository) -> InstrumentedLLMClient:
    extract_mode = (
        "fixture" if settings.llm_provider in {"mock", "offline"} else settings.llm_provider
    )
    return build_research_client(settings, telemetry, mode=extract_mode)


def confined_checkpoint_dir(root: Path) -> Path:
    """Return the checkpoints directory confined under the resolved state root."""
    return confined_path(root, "checkpoints")


async def _context_from_parts(settings: Settings, stores: PipelineStores) -> PipelineContext:
    search = stores.search
    rag_pipeline = stores.rag
    if search is None or rag_pipeline is None:
        embedder = build_embedding_provider(settings)
        if search is None:
            search = SearchService(
                stores.jobs,
                embedder,
                build_search_index(settings, embedder, pool=stores.pool),
                filter_engine=HardFilterEngine(default_profile(settings)),
            )
        if rag_pipeline is None:
            rag_pipeline = RagPipeline(
                embedder,
                budget_tokens=settings.context_budget_tokens,
            )
            await rag_pipeline.prepare()
    if search is None or rag_pipeline is None:
        raise RuntimeError("daily pipeline search and RAG services must be initialized")
    extractor = JobCardExtractor(
        stores.client,
        default_prompt_registry(),
        default_model=settings.llm_default_model,
        max_repair_retries=settings.extraction_max_repair_retries,
    )
    application_service = stores.applications or ApplicationService(
        stores.jobs,
        stores.cards,
        stores.applications_repo,
        rag_pipeline,
        ApplicationPackageGenerator(
            stores.client,
            default_prompt_registry(),
            rag_pipeline.knowledge_base,
            default_model=settings.llm_default_model,
        ),
        extractor,
    )
    research_service = stores.research or CompanyResearchService(
        settings,
        stores.client,
        stores.research_repo,
    )
    return PipelineContext(
        settings=settings,
        jobs=stores.jobs,
        cards=stores.cards,
        research_reports=stores.research_repo,
        telemetry=stores.telemetry,
        extractor=extractor,
        extraction_prompt_version=settings.extraction_prompt_version,
        extraction_model=settings.llm_default_model,
        filters=HardFilterEngine(default_profile(settings)),
        search=search,
        research=research_service,
        applications=application_service,
        checkpointer=stores.checkpointer,
        retry_policy=stores.retry_policy,
        crash_plan=stores.crash_plan,
    )
