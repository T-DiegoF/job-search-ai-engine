"""Wire existing job-search services into a request-scoped MCP runtime."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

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
from job_engine.db.experience import ExperienceChunkRepository
from job_engine.db.experience_memory import InMemoryExperienceChunkRepository
from job_engine.db.experience_postgres import PostgresExperienceChunkRepository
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
from job_engine.ingest.factory import build_connectors
from job_engine.ingest.pipeline import IngestPipeline
from job_engine.llm.client import InstrumentedLLMClient
from job_engine.prompts.registry import default_prompt_registry
from job_engine.rag.pipeline import RagPipeline
from job_engine.search.factory import build_embedding_provider, build_search_index
from job_engine.search.service import SearchService


@dataclass
class MCPRuntime:
    """Application services used by MCP tools and resources."""

    settings: Settings
    jobs: JobRepository
    cards: JobCardRepository
    applications: ApplicationService
    search: SearchService
    research: CompanyResearchService
    extractor: JobCardExtractor
    llm_client: InstrumentedLLMClient
    embedder: Any
    pool: Any = None
    owns_client: bool = True

    async def aclose(self) -> None:
        """Release owned clients, embedders, and database pools."""
        if self.owns_client:
            await self.llm_client.aclose()
        await self.embedder.aclose()
        if self.pool is not None:
            await self.pool.close()


async def build_mcp_runtime(
    settings: Settings,
    *,
    dry_run: bool = True,
    seed_fixtures: bool = False,
) -> MCPRuntime:
    """Create an MCP runtime backed by memory or Postgres stores."""
    pool = None
    if dry_run or not settings.database_url:
        jobs: JobRepository = InMemoryJobRepository()
        cards: JobCardRepository = InMemoryJobCardRepository()
        applications_repo: ApplicationRepository = InMemoryApplicationRepository()
        research_repo: CompanyResearchRepository = InMemoryCompanyResearchRepository()
        telemetry: TelemetryRepository = InMemoryTelemetryRepository()
        experience: ExperienceChunkRepository = InMemoryExperienceChunkRepository()
    else:
        pool = await create_pool(settings.database_url)
        await apply_migrations(pool)
        jobs = PostgresJobRepository(pool)
        cards = PostgresJobCardRepository(pool)
        applications_repo = PostgresApplicationRepository(pool)
        research_repo = PostgresCompanyResearchRepository(pool)
        telemetry = PostgresTelemetryRepository(pool)
        experience = PostgresExperienceChunkRepository(pool)

    embedder = build_embedding_provider(settings)
    search = SearchService(
        jobs,
        embedder,
        build_search_index(settings, embedder, pool=pool),
        filter_engine=HardFilterEngine(default_profile(settings)),
    )
    extract_mode = (
        "fixture" if settings.llm_provider in {"mock", "offline"} else settings.llm_provider
    )
    llm_client = build_research_client(settings, telemetry, mode=extract_mode)
    rag = RagPipeline(embedder, budget_tokens=settings.context_budget_tokens)
    chunks = await rag.prepare()
    await experience.replace_all(chunks, rag.embeddings_in_chunk_order())
    extractor = JobCardExtractor(
        llm_client,
        default_prompt_registry(),
        default_model=settings.llm_default_model,
        max_repair_retries=settings.extraction_max_repair_retries,
    )
    generator = ApplicationPackageGenerator(
        llm_client,
        default_prompt_registry(),
        rag.knowledge_base,
        default_model=settings.llm_default_model,
    )
    runtime = MCPRuntime(
        settings=settings,
        jobs=jobs,
        cards=cards,
        applications=ApplicationService(jobs, cards, applications_repo, rag, generator, extractor),
        search=search,
        research=CompanyResearchService(settings, llm_client, research_repo),
        extractor=extractor,
        llm_client=llm_client,
        embedder=embedder,
        pool=pool,
        owns_client=True,
    )
    if seed_fixtures:
        await seed_fixture_jobs(runtime)
    return runtime


def runtime_from_app_state(state: Any, settings: Settings) -> MCPRuntime:
    """Build a request-scoped runtime from FastAPI application state."""
    extractor = JobCardExtractor(
        state.llm_client,
        default_prompt_registry(),
        default_model=settings.llm_default_model,
        max_repair_retries=settings.extraction_max_repair_retries,
    )
    return MCPRuntime(
        settings=settings,
        jobs=state.repository,
        cards=state.cards,
        applications=state.applications_service,
        search=state.search,
        research=state.research_service,
        extractor=extractor,
        llm_client=state.llm_client,
        embedder=state.embedder,
        pool=getattr(state, "pool", None),
        owns_client=False,
    )


async def seed_fixture_jobs(runtime: MCPRuntime) -> None:
    """Ingest fixture postings so local MCP clients have data to query."""
    connectors, client = build_connectors(runtime.settings, mode="fixture")
    try:
        await IngestPipeline(connectors, runtime.jobs).run()
    finally:
        if client is not None:
            await client.aclose()
