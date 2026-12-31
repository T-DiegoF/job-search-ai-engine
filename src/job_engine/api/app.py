"""FastAPI service for ingestion, extraction, evals, search, applications, and research."""

from __future__ import annotations

import base64
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from decimal import Decimal
from typing import Literal

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import FileResponse, HTMLResponse, RedirectResponse, Response
from pydantic import BaseModel, ConfigDict, Field

from job_engine.agents.factory import build_research_client
from job_engine.agents.models import CompanyResearchReport
from job_engine.agents.service import CompanyResearchService
from job_engine.applications.errors import ApplicationGenerationError
from job_engine.applications.generator import ApplicationPackageGenerator
from job_engine.applications.models import (
    ApplicationDecisionRequest,
    ApplicationListResponse,
    ApplicationPackage,
)
from job_engine.applications.service import (
    ApplicationDecisionError,
    ApplicationNotFoundError,
    ApplicationService,
    JobNotFoundError,
)
from job_engine.config import Settings, get_settings
from job_engine.db.applications import ApplicationRepository
from job_engine.db.applications_memory import InMemoryApplicationRepository
from job_engine.db.applications_postgres import PostgresApplicationRepository
from job_engine.db.cards import JobCardRepository
from job_engine.db.cards_memory import InMemoryJobCardRepository
from job_engine.db.cards_postgres import PostgresJobCardRepository
from job_engine.db.experience import ExperienceChunkRepository
from job_engine.db.experience_memory import InMemoryExperienceChunkRepository
from job_engine.db.experience_postgres import PostgresExperienceChunkRepository
from job_engine.db.feedback_memory import InMemoryFeedbackRepository
from job_engine.db.feedback_postgres import PostgresFeedbackRepository
from job_engine.db.interviews import InterviewRepository
from job_engine.db.interviews_memory import InMemoryInterviewRepository
from job_engine.db.interviews_postgres import PostgresInterviewRepository
from job_engine.db.memory import InMemoryJobRepository
from job_engine.db.migrate import apply_migrations
from job_engine.db.postgres import PostgresJobRepository, create_pool
from job_engine.db.repository import JobListFilters, JobRepository
from job_engine.db.research import CompanyResearchRepository
from job_engine.db.research_memory import InMemoryCompanyResearchRepository
from job_engine.db.research_postgres import PostgresCompanyResearchRepository
from job_engine.db.telemetry import TelemetryRepository
from job_engine.db.telemetry_memory import InMemoryTelemetryRepository
from job_engine.db.telemetry_postgres import PostgresTelemetryRepository
from job_engine.domain.job_card import JobCard
from job_engine.domain.models import IngestReport, JobPosting
from job_engine.evals.models import EvalRunResult
from job_engine.evals.redteam import run_redteam_eval
from job_engine.evals.runner import DEFAULT_EVAL_PROMPT_ID, run_evals
from job_engine.extract.pipeline import JobCardExtractor
from job_engine.extract.service import ExtractionService, ExtractRunReport
from job_engine.filters.engine import HardFilterEngine, default_profile
from job_engine.finetune.adhoc import posting_from_text
from job_engine.finetune.benchmark import get_triage_runtime, run_finetune_benchmark
from job_engine.finetune.models import ClassificationResult, FinetuneBenchmarkReport
from job_engine.ingest.factory import build_connectors
from job_engine.ingest.pipeline import IngestPipeline
from job_engine.llm.client import InstrumentedLLMClient
from job_engine.llm.models import LLMCallRecord, TelemetryListFilters, TelemetrySummary
from job_engine.llm.telemetry import summarize_calls
from job_engine.logging import configure_logging, get_logger
from job_engine.mcp.runtime import runtime_from_app_state
from job_engine.mcp.transport import handle_http_mcp
from job_engine.multimodal.errors import MultimodalError
from job_engine.multimodal.factory import build_document_ingestor, build_vision_provider
from job_engine.multimodal.ingestor import DocumentIngestor
from job_engine.multimodal.models import MultimodalIngestResult, VisionDetail
from job_engine.multimodal.paths import confined_file, default_fixture_dir, validate_safe_name
from job_engine.ops.factory import build_ops_runtime
from job_engine.ops.models import (
    AlertListResponse,
    OpsDashboard,
    SoakReport,
    SoakRunRequest,
    TraceListResponse,
)
from job_engine.ops.runtime import get_ops_runtime
from job_engine.ops.soak import run_soak
from job_engine.orchestration.checkpointer import Checkpointer
from job_engine.orchestration.checkpointer_memory import InMemoryCheckpointer
from job_engine.orchestration.checkpointer_postgres import PostgresCheckpointer
from job_engine.orchestration.daily_pipeline import DailyPipeline
from job_engine.orchestration.errors import WorkflowConflictError, WorkflowNotFoundError
from job_engine.orchestration.factory import pipeline_from_app_state
from job_engine.orchestration.models import (
    DailyWorkflowResponse,
    DailyWorkflowResumeRequest,
    DailyWorkflowStartRequest,
)
from job_engine.orchestration.queue import InMemoryTaskQueue, PostgresTaskQueue, TaskQueue
from job_engine.product.demo import seed_demo_workspace, workspace_from_app_state
from job_engine.product.feedback import FeedbackService
from job_engine.product.inspect import JobNotFoundForConfidence, assess_stored_job
from job_engine.product.models import (
    ConfidenceAssessment,
    DemoSummary,
    FeedbackAnalytics,
    FeedbackCreateRequest,
    FeedbackRecord,
)
from job_engine.prompts.registry import default_prompt_registry
from job_engine.rag.pipeline import RagPipeline
from job_engine.search.factory import build_embedding_provider, build_search_index
from job_engine.search.models import (
    DuplicateSearchResponse,
    RankedSearchResponse,
    RetrievalMode,
)
from job_engine.search.service import SearchService
from job_engine.security.audit import SecurityAuditRepository
from job_engine.security.factory import build_audit_repository
from job_engine.security.models import RedTeamReport, SecurityAuditEvent
from job_engine.security.policy import SecurityPolicyEngine, set_default_policy_engine
from job_engine.ui import UI_DIR
from job_engine.voice.errors import InterviewConflictError, InterviewNotFoundError, VoiceError
from job_engine.voice.factory import (
    build_interview_simulator,
    build_stt_provider,
    build_tts_provider,
)
from job_engine.voice.models import (
    InterviewFeedbackReport,
    InterviewSession,
    InterviewStartResult,
    InterviewTurnResult,
)
from job_engine.voice.simulator import InterviewSimulator

logger = get_logger(__name__)


class HealthResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    status: str
    stored_jobs: int


class JobOut(BaseModel):
    model_config = ConfigDict(extra="forbid")

    job: JobPosting
    passed_filters: bool | None = None
    rejection_reasons: list[str] = Field(default_factory=list)


class JobListResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    total_returned: int
    jobs: list[JobOut]


class IngestRunRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    mode: Literal["fixture", "live"] = "fixture"
    apply_filters: bool = False


class IngestRunResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    report: IngestReport
    passed_filters: int | None = None
    rejected_filters: int | None = None


class TelemetryListResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    total_returned: int
    calls: list[LLMCallRecord]


class ExtractRunRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    mode: Literal["fixture", "offline", "live"] = "fixture"
    prompt_version: str | None = None
    model: str | None = None
    apply_filters: bool = False
    ingest_first: bool = True


class JobCardResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    card: JobCard


class EvalRunRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    mode: Literal["offline", "live"] = "offline"
    prompt_version: str = DEFAULT_EVAL_PROMPT_ID
    model: str | None = None
    apply_gate: bool = True


class ResearchRunRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    mode: Literal["fixture", "live"] = "fixture"
    max_steps: int | None = Field(default=None, ge=1, le=32)
    max_cost_usd: Decimal | None = Field(default=None, ge=0)
    model: str | None = None


class MultimodalIngestRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    fixture_path: str | None = None
    filename: str | None = None
    content_base64: str | None = None
    vision_detail: VisionDetail = "low"
    apply_filters: bool = True


class InterviewStartRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    job_id: str
    include_audio: bool = True


class FinetuneClassifyRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    title: str
    description_raw: str
    location: str | None = None
    company_name: str = "Unknown"
    external_id: str = "adhoc"


class InterviewTurnRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    transcript: str | None = None
    audio_wav_base64: str | None = None
    interrupted: bool = False
    barge_in_at_ms: float | None = Field(default=None, ge=0)
    include_audio: bool = True


def create_app(
    *,
    settings: Settings | None = None,
    repository: JobRepository | None = None,
    telemetry_repository: TelemetryRepository | None = None,
    card_repository: JobCardRepository | None = None,
    llm_client: InstrumentedLLMClient | None = None,
    search_service: SearchService | None = None,
    application_repository: ApplicationRepository | None = None,
    experience_repository: ExperienceChunkRepository | None = None,
    research_repository: CompanyResearchRepository | None = None,
    checkpointer: Checkpointer | None = None,
    task_queue: TaskQueue | None = None,
    interview_repository: InterviewRepository | None = None,
) -> FastAPI:
    """Application factory used by uvicorn and tests."""
    settings = settings or get_settings()
    configure_logging(settings.log_level)

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        pool = None
        owned_client = False
        if repository is not None:
            app.state.repository = repository
            app.state.telemetry = telemetry_repository or InMemoryTelemetryRepository()
            app.state.cards = card_repository or InMemoryJobCardRepository()
            app.state.applications = application_repository or InMemoryApplicationRepository()
            app.state.experience = experience_repository or InMemoryExperienceChunkRepository()
            app.state.research = research_repository or InMemoryCompanyResearchRepository()
            app.state.checkpointer = checkpointer or InMemoryCheckpointer()
            app.state.task_queue = task_queue or InMemoryTaskQueue()
            app.state.interviews = interview_repository or InMemoryInterviewRepository()
            app.state.security_audit = build_audit_repository()
            app.state.feedback = InMemoryFeedbackRepository()
        elif settings.database_url:
            pool = await create_pool(settings.database_url)
            await apply_migrations(pool)
            app.state.repository = PostgresJobRepository(pool)
            app.state.telemetry = telemetry_repository or PostgresTelemetryRepository(pool)
            app.state.cards = card_repository or PostgresJobCardRepository(pool)
            app.state.applications = application_repository or PostgresApplicationRepository(pool)
            app.state.experience = experience_repository or PostgresExperienceChunkRepository(pool)
            app.state.research = research_repository or PostgresCompanyResearchRepository(pool)
            app.state.pool = pool
            app.state.checkpointer = checkpointer or PostgresCheckpointer(pool)
            app.state.task_queue = task_queue or PostgresTaskQueue(pool)
            app.state.interviews = interview_repository or PostgresInterviewRepository(pool)
            app.state.security_audit = build_audit_repository(pool)
            app.state.feedback = PostgresFeedbackRepository(pool)
        else:
            app.state.repository = InMemoryJobRepository()
            app.state.telemetry = telemetry_repository or InMemoryTelemetryRepository()
            app.state.cards = card_repository or InMemoryJobCardRepository()
            app.state.applications = application_repository or InMemoryApplicationRepository()
            app.state.experience = experience_repository or InMemoryExperienceChunkRepository()
            app.state.research = research_repository or InMemoryCompanyResearchRepository()
            app.state.checkpointer = checkpointer or InMemoryCheckpointer()
            app.state.task_queue = task_queue or InMemoryTaskQueue()
            app.state.interviews = interview_repository or InMemoryInterviewRepository()
            app.state.security_audit = build_audit_repository()
            app.state.feedback = InMemoryFeedbackRepository()
        app.state.latest_eval = None
        app.state.latest_demo = None
        app.state.feedback_service = FeedbackService(app.state.feedback)
        app.state.latest_redteam = None
        app.state.security_policy = set_default_policy_engine(
            SecurityPolicyEngine(app.state.security_audit)
        )
        app.state.embedder = build_embedding_provider(settings)
        pool_for_search = pool if settings.database_url and repository is None else None
        app.state.search = search_service or SearchService(
            app.state.repository,
            app.state.embedder,
            build_search_index(settings, app.state.embedder, pool=pool_for_search),
            filter_engine=HardFilterEngine(default_profile(settings)),
        )
        if llm_client is not None:
            app.state.llm_client = llm_client
        else:
            extract_mode = (
                "fixture" if settings.llm_provider in {"mock", "offline"} else settings.llm_provider
            )
            app.state.llm_client = build_research_client(
                settings,
                app.state.telemetry,
                mode=extract_mode,
            )
            owned_client = True
        rag = RagPipeline(
            app.state.embedder,
            budget_tokens=settings.context_budget_tokens,
        )
        chunks = await rag.prepare()
        await app.state.experience.replace_all(chunks, rag.embeddings_in_chunk_order())
        extractor = JobCardExtractor(
            app.state.llm_client,
            default_prompt_registry(),
            default_model=settings.llm_default_model,
            max_repair_retries=settings.extraction_max_repair_retries,
        )
        generator = ApplicationPackageGenerator(
            app.state.llm_client,
            default_prompt_registry(),
            rag.knowledge_base,
            default_model=settings.llm_default_model,
        )
        app.state.rag = rag
        app.state.applications_service = ApplicationService(
            app.state.repository,
            app.state.cards,
            app.state.applications,
            rag,
            generator,
            extractor,
        )
        app.state.research_service = CompanyResearchService(
            settings,
            app.state.llm_client,
            app.state.research,
        )
        speech_mode = (
            "fixture" if settings.llm_provider in {"mock", "offline"} else settings.llm_provider
        )
        app.state.vision = build_vision_provider(settings, mode=speech_mode)
        app.state.stt = build_stt_provider(settings, mode=speech_mode)
        app.state.tts = build_tts_provider(settings, mode=speech_mode)
        app.state.multimodal = build_document_ingestor(
            settings,
            vision=app.state.vision,
            jobs=app.state.repository,
            cards=app.state.cards,
            llm_client=app.state.llm_client,
            telemetry=app.state.telemetry,
        )
        app.state.interview_simulator = build_interview_simulator(
            settings,
            jobs=app.state.repository,
            cards=app.state.cards,
            sessions=app.state.interviews,
            llm_client=app.state.llm_client,
            stt=app.state.stt,
            tts=app.state.tts,
            mode=speech_mode,
        )
        app.state.settings = settings
        pool_for_ops = pool if settings.database_url and repository is None else None
        app.state.ops = build_ops_runtime(pool_for_ops, guards_enabled=True)
        app.state.last_soak = None
        app.state.latest_finetune = None
        logger.info("api_started", storage="postgres" if settings.database_url else "memory")
        try:
            yield
        finally:
            if owned_client:
                await app.state.llm_client.aclose()
            await app.state.vision.aclose()
            await app.state.stt.aclose()
            await app.state.tts.aclose()
            await app.state.embedder.aclose()
            if pool is not None:
                await pool.close()

    app = FastAPI(
        title="Job Search AI Engine",
        version="0.14.0",
        description=(
            "Module 0 ingestion and hard filters, Module 1 LLM telemetry, "
            "Module 2 structured job-card extraction, Module 3 evaluations, "
            "Module 4 hybrid search, Module 5 grounded applications, "
            "Module 6 company research, Module 7 stateless MCP, "
            "Module 8 durable daily orchestration, "
            "Module 9 multimodal ingest plus voice interviews, "
            "Module 10 OWASP LLM security guards plus red-team evaluation, "
            "Module 11 production observability, routing, caching, and alerts, "
            "Module 12 open-model local inference plus distilled job triage, and "
            "Module 13 AI UX, uncertainty, human feedback, and the fictional demo."
        ),
        lifespan=lifespan,
    )

    @app.get("/", include_in_schema=False)
    async def root() -> RedirectResponse:
        return RedirectResponse(url="/ui", status_code=307)

    @app.get("/health", response_model=HealthResponse)
    async def health() -> HealthResponse:
        repo: JobRepository = app.state.repository
        return HealthResponse(status="ok", stored_jobs=await repo.count())

    @app.get("/jobs", response_model=JobListResponse)
    async def list_jobs(
        source: str | None = None,
        remote_policy: str | None = None,
        company_name: str | None = None,
        q: str | None = None,
        apply_filters: bool = Query(default=False),
        passed_only: bool = Query(default=False),
        limit: int = Query(default=50, ge=1, le=500),
        offset: int = Query(default=0, ge=0),
    ) -> JobListResponse:
        repo: JobRepository = app.state.repository
        stored = await repo.list_jobs(
            JobListFilters(
                source=source,
                remote_policy=remote_policy,
                company_name=company_name,
                query=q,
                limit=limit,
                offset=offset,
            )
        )
        engine = HardFilterEngine(default_profile(settings))
        output: list[JobOut] = []
        for job in stored:
            if apply_filters or passed_only:
                result = engine.evaluate(job)
                if passed_only and not result.passed:
                    continue
                output.append(
                    JobOut(
                        job=job,
                        passed_filters=result.passed,
                        rejection_reasons=result.rejection_reasons,
                    )
                )
            else:
                output.append(JobOut(job=job))
        return JobListResponse(total_returned=len(output), jobs=output)

    @app.post("/ingest/run", response_model=IngestRunResponse)
    async def ingest_run(payload: IngestRunRequest | None = None) -> IngestRunResponse:
        request = payload or IngestRunRequest()
        repo: JobRepository = app.state.repository
        connectors, client = build_connectors(settings, mode=request.mode)
        try:
            pipeline = IngestPipeline(connectors, repo)
            report = await pipeline.run()
        finally:
            if client is not None:
                await client.aclose()

        passed_count: int | None = None
        rejected_count: int | None = None
        if request.apply_filters:
            engine = HardFilterEngine(default_profile(settings))
            jobs = await repo.list_jobs(JobListFilters(limit=500, offset=0))
            results = [engine.evaluate(job) for job in jobs]
            passed_count = sum(1 for result in results if result.passed)
            rejected_count = sum(1 for result in results if not result.passed)

        return IngestRunResponse(
            report=report,
            passed_filters=passed_count,
            rejected_filters=rejected_count,
        )

    @app.get("/llm/telemetry", response_model=TelemetryListResponse)
    async def list_llm_telemetry(
        model: str | None = None,
        task_name: str | None = None,
        status: Literal["success", "error"] | None = None,
        limit: int = Query(default=50, ge=1, le=500),
    ) -> TelemetryListResponse:
        ledger: TelemetryRepository = app.state.telemetry
        calls = await ledger.list_calls(
            TelemetryListFilters(
                model=model,
                task_name=task_name,
                status=status,
                limit=limit,
            )
        )
        return TelemetryListResponse(total_returned=len(calls), calls=calls)

    @app.get("/llm/telemetry/summary", response_model=TelemetrySummary)
    async def llm_telemetry_summary() -> TelemetrySummary:
        ledger: TelemetryRepository = app.state.telemetry
        return summarize_calls(await ledger.list_all())

    @app.post("/extract/run", response_model=ExtractRunReport)
    async def extract_run(payload: ExtractRunRequest | None = None) -> ExtractRunReport:
        request = payload or ExtractRunRequest()
        repo: JobRepository = app.state.repository
        if request.ingest_first and request.mode == "fixture":
            connectors, client = build_connectors(settings, mode="fixture")
            try:
                await IngestPipeline(connectors, repo).run()
            finally:
                if client is not None:
                    await client.aclose()
        prompt_version = request.prompt_version or settings.extraction_prompt_version
        model = request.model or settings.llm_default_model
        extractor = JobCardExtractor(
            app.state.llm_client,
            default_prompt_registry(),
            default_model=model,
            max_repair_retries=settings.extraction_max_repair_retries,
        )
        service = ExtractionService(
            extractor,
            repo,
            app.state.cards,
            filter_engine=HardFilterEngine(default_profile(settings)),
        )
        return await service.run(
            prompt_version=prompt_version,
            model=model,
            apply_filters=request.apply_filters,
        )

    @app.get("/jobs/{job_id}/card", response_model=JobCardResponse)
    async def get_job_card(
        job_id: str,
        prompt_version: str | None = None,
    ) -> JobCardResponse:
        repo: JobRepository = app.state.repository
        job = await repo.get_by_public_id(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail="Job posting not found")
        cards: JobCardRepository = app.state.cards
        card = await cards.get(job_id, prompt_version=prompt_version)
        if card is None:
            raise HTTPException(status_code=404, detail="Job card not found")
        return JobCardResponse(card=card)

    @app.post("/evals/run")
    async def evals_run(payload: EvalRunRequest | None = None) -> EvalRunResult:
        request = payload or EvalRunRequest()
        result = await run_evals(
            prompt_version=request.prompt_version,
            mode=request.mode,
            model=request.model or settings.llm_default_model,
            settings=settings,
            telemetry=app.state.telemetry,
            apply_gate=request.apply_gate,
        )
        app.state.latest_eval = result
        return result

    @app.get(
        "/evals/latest",
        responses={404: {"description": "No eval run has been recorded yet"}},
    )
    async def evals_latest() -> EvalRunResult:
        latest = app.state.latest_eval
        if not isinstance(latest, EvalRunResult):
            raise HTTPException(status_code=404, detail="No eval run has been recorded yet")
        return latest

    @app.get("/search/ranked", response_model=RankedSearchResponse)
    async def search_ranked(
        mode: RetrievalMode = Query(default="hybrid"),
        top_k: int = Query(default=10, ge=1, le=100),
        apply_hard_filters: bool = Query(default=True),
        rerank: bool = Query(default=True),
        q: str | None = None,
    ) -> RankedSearchResponse:
        service: SearchService = app.state.search
        results = await service.ranked_search(
            mode=mode,
            top_k=top_k,
            apply_hard_filters=apply_hard_filters,
            rerank=rerank,
            query=q,
        )
        query_text = q or "candidate profile"
        return RankedSearchResponse(
            mode=mode,
            query=query_text,
            top_k=top_k,
            apply_hard_filters=apply_hard_filters,
            rerank=rerank,
            total_returned=len(results),
            results=results,
        )

    @app.get("/jobs/duplicates", response_model=DuplicateSearchResponse)
    async def job_duplicates() -> DuplicateSearchResponse:
        service: SearchService = app.state.search
        groups = await service.duplicate_groups()
        return DuplicateSearchResponse(total_groups=len(groups), groups=groups)

    @app.post("/applications/generate/{job_id}", response_model=ApplicationPackage)
    async def generate_application(job_id: str) -> ApplicationPackage:
        service: ApplicationService = app.state.applications_service
        try:
            return await service.generate_for_job(
                job_id,
                model=settings.llm_default_model,
                budget_tokens=settings.context_budget_tokens,
            )
        except JobNotFoundError as exc:
            raise HTTPException(status_code=404, detail="Job posting not found") from exc
        except ApplicationGenerationError as exc:
            raise HTTPException(status_code=422, detail=exc.last_errors or str(exc)) from exc

    @app.get("/applications", response_model=ApplicationListResponse)
    async def list_applications(
        limit: int = Query(default=50, ge=1, le=200),
    ) -> ApplicationListResponse:
        service: ApplicationService = app.state.applications_service
        packages = await service.list_packages(limit=limit)
        return ApplicationListResponse(total_returned=len(packages), applications=packages)

    @app.get("/applications/{application_id}", response_model=ApplicationPackage)
    async def get_application(application_id: str) -> ApplicationPackage:
        service: ApplicationService = app.state.applications_service
        try:
            return await service.get_package(application_id)
        except ApplicationNotFoundError as exc:
            raise HTTPException(status_code=404, detail="Application package not found") from exc

    @app.post("/applications/{application_id}/decision", response_model=ApplicationPackage)
    async def decide_application(
        application_id: str,
        payload: ApplicationDecisionRequest,
    ) -> ApplicationPackage:
        service: ApplicationService = app.state.applications_service
        try:
            return await service.decide(
                application_id,
                decision=payload.decision,
                note=payload.note,
            )
        except ApplicationNotFoundError as exc:
            raise HTTPException(status_code=404, detail="Application package not found") from exc
        except ApplicationDecisionError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc

    @app.post("/research/{company_name}", response_model=CompanyResearchReport)
    async def research_company(
        company_name: str,
        payload: ResearchRunRequest | None = None,
    ) -> CompanyResearchReport:
        request = payload or ResearchRunRequest()
        cleaned = " ".join(company_name.split())
        if not cleaned:
            raise HTTPException(status_code=422, detail="company_name must not be empty")
        service: CompanyResearchService = app.state.research_service
        return await service.research(
            cleaned,
            source_mode=request.mode,
            max_steps=request.max_steps,
            max_cost_usd=request.max_cost_usd,
            model=request.model,
        )

    @app.get("/research/{company_name}", response_model=CompanyResearchReport)
    async def get_company_research(company_name: str) -> CompanyResearchReport:
        service: CompanyResearchService = app.state.research_service
        report = await service.get(company_name)
        if report is None:
            raise HTTPException(status_code=404, detail="Company research report not found")
        return report

    @app.post("/mcp")
    async def mcp_endpoint(request: Request) -> Response:
        runtime = runtime_from_app_state(app.state, settings)
        return await handle_http_mcp(request, runtime, settings)

    @app.post("/workflows/daily/start", response_model=DailyWorkflowResponse)
    async def start_daily_workflow(
        payload: DailyWorkflowStartRequest | None = None,
    ) -> DailyWorkflowResponse:
        request = payload or DailyWorkflowStartRequest()
        pipeline = await _workflow_pipeline(app, settings)
        state = await pipeline.start(
            run_id=request.run_id,
            mode=request.mode,
            top_k=request.top_k,
        )
        return await pipeline.describe(state.run_id)

    @app.get("/workflows/{run_id}", response_model=DailyWorkflowResponse)
    async def get_workflow(run_id: str) -> DailyWorkflowResponse:
        pipeline = await _workflow_pipeline(app, settings)
        try:
            return await pipeline.describe(run_id)
        except WorkflowNotFoundError as exc:
            raise HTTPException(status_code=404, detail="Workflow run not found") from exc

    @app.post("/workflows/{run_id}/resume", response_model=DailyWorkflowResponse)
    async def resume_workflow(
        run_id: str,
        payload: DailyWorkflowResumeRequest | None = None,
    ) -> DailyWorkflowResponse:
        request = payload or DailyWorkflowResumeRequest()
        pipeline = await _workflow_pipeline(app, settings)
        try:
            state = await pipeline.resume(run_id, approvals=request.approvals or None)
        except WorkflowNotFoundError as exc:
            raise HTTPException(status_code=404, detail="Workflow run not found") from exc
        except WorkflowConflictError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        return await pipeline.describe(state.run_id)

    @app.post("/multimodal/ingest")
    async def multimodal_ingest(payload: MultimodalIngestRequest) -> MultimodalIngestResult:
        ingestor: DocumentIngestor = app.state.multimodal
        try:
            file_bytes, filename = _multimodal_payload(payload, settings)
            return await ingestor.ingest_bytes(
                file_bytes,
                filename=filename,
                detail=payload.vision_detail,
                apply_filters=payload.apply_filters,
            )
        except MultimodalError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @app.post("/interviews/start")
    async def start_interview(payload: InterviewStartRequest) -> InterviewStartResult:
        simulator: InterviewSimulator = app.state.interview_simulator
        try:
            return await simulator.start(payload.job_id, include_audio=payload.include_audio)
        except InterviewNotFoundError as exc:
            raise HTTPException(status_code=404, detail="Job posting not found") from exc

    @app.post("/interviews/{session_id}/turn")
    async def interview_turn(
        session_id: str,
        payload: InterviewTurnRequest,
    ) -> InterviewTurnResult:
        simulator: InterviewSimulator = app.state.interview_simulator
        audio_wav = _decode_optional_audio(payload.audio_wav_base64)
        try:
            return await simulator.submit_turn(
                session_id,
                transcript=payload.transcript,
                audio_wav=audio_wav,
                interrupted=payload.interrupted,
                barge_in_at_ms=payload.barge_in_at_ms,
                include_audio=payload.include_audio,
            )
        except InterviewNotFoundError as exc:
            raise HTTPException(status_code=404, detail="Interview session not found") from exc
        except (InterviewConflictError, VoiceError) as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc

    @app.post("/interviews/{session_id}/finish")
    async def finish_interview(session_id: str) -> InterviewFeedbackReport:
        simulator: InterviewSimulator = app.state.interview_simulator
        try:
            return await simulator.finish(session_id)
        except InterviewNotFoundError as exc:
            raise HTTPException(status_code=404, detail="Interview session not found") from exc
        except InterviewConflictError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc

    @app.get("/interviews/{session_id}")
    async def get_interview(session_id: str) -> InterviewSession:
        simulator: InterviewSimulator = app.state.interview_simulator
        try:
            return await simulator.get_session(session_id)
        except InterviewNotFoundError as exc:
            raise HTTPException(status_code=404, detail="Interview session not found") from exc
        except VoiceError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @app.post("/security/redteam/run")
    async def security_redteam_run() -> RedTeamReport:
        result = await run_redteam_eval(settings=settings)
        app.state.latest_redteam = result
        return result

    @app.get("/security/audit")
    async def security_audit(limit: int = Query(default=50, ge=1, le=200)) -> dict[str, object]:
        audit: SecurityAuditRepository = app.state.security_audit
        events: list[SecurityAuditEvent] = await audit.list_recent(limit=limit)
        return {
            "total_returned": len(events),
            "events": [event.model_dump(mode="json") for event in events],
        }

    @app.get("/ops/dashboard")
    async def ops_dashboard() -> OpsDashboard:
        last_soak: SoakReport | None = app.state.last_soak
        if last_soak is not None:
            return last_soak.dashboard
        runtime = get_ops_runtime()
        return await runtime.dashboard()

    @app.get("/ops/traces")
    async def ops_traces(limit: int = Query(default=50, ge=1, le=500)) -> TraceListResponse:
        runtime = get_ops_runtime()
        spans = runtime.tracer.recent_spans(limit=limit)
        last_soak: SoakReport | None = app.state.last_soak
        if last_soak is not None and not spans:
            spans = last_soak.dashboard.recent_traces[:limit]
        return TraceListResponse(total_returned=len(spans), spans=spans)

    @app.get("/ops/alerts")
    async def ops_alerts(limit: int = Query(default=100, ge=1, le=500)) -> AlertListResponse:
        runtime = get_ops_runtime()
        alerts = await runtime.alerts.list_alerts(limit=limit)
        last_soak: SoakReport | None = app.state.last_soak
        if last_soak is not None and not alerts:
            alerts = last_soak.dashboard.active_alerts
        active = [alert for alert in alerts if alert.status == "firing"]
        historical = [alert for alert in alerts if alert.status != "firing"]
        if not historical:
            historical = alerts
        return AlertListResponse(active=active, historical=historical)

    @app.post("/ops/soak")
    async def ops_soak(payload: SoakRunRequest = SoakRunRequest()) -> SoakReport:
        report = await run_soak(days=payload.days)
        app.state.last_soak = report
        pool = getattr(app.state, "pool", None)
        app.state.ops = build_ops_runtime(pool, guards_enabled=True)
        return report

    @app.post("/finetune/benchmark")
    async def finetune_benchmark() -> FinetuneBenchmarkReport:
        report = await run_finetune_benchmark(settings=settings)
        app.state.latest_finetune = report
        return report

    @app.post("/finetune/classify")
    async def finetune_classify(payload: FinetuneClassifyRequest) -> ClassificationResult:
        classifier, _bundle = get_triage_runtime().ensure_trained()
        job = posting_from_text(
            title=payload.title,
            description_raw=payload.description_raw,
            location=payload.location,
            company_name=payload.company_name,
            external_id=payload.external_id,
        )
        return classifier.classify_posting(job)

    @app.post("/feedback")
    async def record_feedback(payload: FeedbackCreateRequest) -> FeedbackRecord:
        service: FeedbackService = app.state.feedback_service
        return await service.record(payload)

    @app.get("/feedback/summary")
    async def feedback_summary() -> FeedbackAnalytics:
        service: FeedbackService = app.state.feedback_service
        return await service.summarize()

    @app.get("/jobs/{job_id}/confidence")
    async def job_confidence(job_id: str) -> ConfidenceAssessment:
        try:
            return await assess_stored_job(
                job_id,
                jobs=app.state.repository,
                cards=app.state.cards,
                applications=app.state.applications_service,
                filter_engine=HardFilterEngine(default_profile(settings)),
            )
        except JobNotFoundForConfidence as exc:
            raise HTTPException(status_code=404, detail="Job posting not found") from exc

    @app.post("/demo/seed")
    async def seed_demo() -> DemoSummary:
        workspace = workspace_from_app_state(settings, app.state)
        summary = await seed_demo_workspace(workspace)
        app.state.latest_demo = summary
        app.state.last_soak = await run_soak(days=14)
        pool = getattr(app.state, "pool", None)
        app.state.ops = build_ops_runtime(pool, guards_enabled=True)
        return summary

    @app.get("/ui", response_class=HTMLResponse)
    async def approval_ui() -> HTMLResponse:
        html = (UI_DIR / "index.html").read_text(encoding="utf-8")
        return HTMLResponse(content=html)

    @app.get("/ui/styles.css")
    async def approval_ui_styles() -> FileResponse:
        return FileResponse(UI_DIR / "styles.css", media_type="text/css")

    @app.get("/ui/app.js")
    async def approval_ui_script() -> FileResponse:
        return FileResponse(UI_DIR / "app.js", media_type="text/javascript")

    @app.get("/ui/favicon.svg")
    async def approval_ui_favicon() -> FileResponse:
        return FileResponse(UI_DIR / "favicon.svg", media_type="image/svg+xml")

    @app.get("/favicon.ico")
    async def favicon() -> FileResponse:
        return FileResponse(UI_DIR / "favicon.svg", media_type="image/svg+xml")

    return app


async def _workflow_pipeline(app: FastAPI, settings: Settings) -> DailyPipeline:
    return await pipeline_from_app_state(settings, app.state)


def _multimodal_payload(
    payload: MultimodalIngestRequest,
    settings: Settings,
) -> tuple[bytes, str]:
    if payload.fixture_path:
        base = settings.multimodal_fixtures_dir
        if not base.is_absolute():
            resolved_base = default_fixture_dir() if not base.exists() else base.resolve()
        else:
            resolved_base = base.resolve()
        target = confined_file(resolved_base, payload.fixture_path)
        return target.read_bytes(), target.name
    if payload.content_base64 and payload.filename:
        filename = validate_safe_name(payload.filename, field_name="filename")
        try:
            content = base64.b64decode(payload.content_base64, validate=True)
        except Exception as exc:
            raise MultimodalError("content_base64 is not valid base64") from exc
        return content, filename
    raise MultimodalError("provide fixture_path or filename plus content_base64")


def _decode_optional_audio(audio_wav_base64: str | None) -> bytes | None:
    if not audio_wav_base64:
        return None
    try:
        return base64.b64decode(audio_wav_base64, validate=True)
    except Exception as exc:
        raise HTTPException(status_code=422, detail="audio_wav_base64 is not valid base64") from exc


app = create_app()


def run() -> None:
    """Uvicorn entrypoint. Binds to localhost unless API_HOST is set."""
    import os

    import uvicorn

    host = os.environ.get("API_HOST", "127.0.0.1")
    uvicorn.run("job_engine.api.app:app", host=host, port=8000, reload=False)
