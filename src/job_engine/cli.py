"""CLI entrypoint for ingestion, extraction, evals, search, research, MCP, and the API."""

from __future__ import annotations

import argparse
import asyncio
import json
from decimal import Decimal
from pathlib import Path
from typing import Any

from job_engine.agents.factory import build_research_client
from job_engine.agents.service import CompanyResearchService
from job_engine.config import Settings, get_settings
from job_engine.db.cards import JobCardRepository
from job_engine.db.cards_memory import InMemoryJobCardRepository
from job_engine.db.cards_postgres import PostgresJobCardRepository
from job_engine.db.interviews_memory import InMemoryInterviewRepository
from job_engine.db.interviews_postgres import PostgresInterviewRepository
from job_engine.db.memory import InMemoryJobRepository
from job_engine.db.migrate import apply_migrations
from job_engine.db.postgres import PostgresJobRepository, create_pool
from job_engine.db.repository import JobListFilters, JobRepository
from job_engine.db.research_memory import InMemoryCompanyResearchRepository
from job_engine.db.research_postgres import PostgresCompanyResearchRepository
from job_engine.db.telemetry import TelemetryRepository
from job_engine.db.telemetry_memory import InMemoryTelemetryRepository
from job_engine.db.telemetry_postgres import PostgresTelemetryRepository
from job_engine.evals.faithfulness_report import render_faithfulness_markdown
from job_engine.evals.faithfulness_runner import run_faithfulness_eval
from job_engine.evals.redteam import run_redteam_eval
from job_engine.evals.redteam_report import render_redteam_markdown
from job_engine.evals.report import render_compare_markdown
from job_engine.evals.report import render_markdown as render_eval_markdown
from job_engine.evals.retrieval import run_retrieval_eval
from job_engine.evals.retrieval_report import render_retrieval_markdown
from job_engine.evals.runner import DEFAULT_EVAL_PROMPT_ID, compare_prompts, run_evals
from job_engine.evals.trajectories import run_trajectory_eval
from job_engine.evals.trajectory_report import render_trajectory_markdown
from job_engine.extract.factory import build_extraction_client
from job_engine.extract.pipeline import JobCardExtractor
from job_engine.extract.service import ExtractionService
from job_engine.filters.engine import HardFilterEngine, default_profile
from job_engine.finetune.benchmark import run_finetune_benchmark
from job_engine.finetune.dataset import export_finetune_dataset, prepare_finetune_dataset
from job_engine.finetune.report import (
    render_dataset_markdown,
    render_finetune_json,
    render_finetune_markdown,
)
from job_engine.ingest.factory import build_connectors
from job_engine.ingest.pipeline import IngestPipeline
from job_engine.llm.benchmark import (
    LIVE_ANTHROPIC_MODELS,
    LIVE_OPENAI_MODELS,
    OFFLINE_MODELS,
    BenchmarkReport,
    build_offline_mock,
    merge_reports,
    render_markdown,
    run_benchmark,
)
from job_engine.llm.client import InstrumentedLLMClient
from job_engine.llm.factory import build_llm_client
from job_engine.logging import configure_logging
from job_engine.mcp.inspect import inspect_http, inspect_in_process, render_inspect_summary
from job_engine.mcp.runtime import build_mcp_runtime
from job_engine.mcp.transport import serve_stdio
from job_engine.multimodal.errors import MultimodalError
from job_engine.multimodal.factory import build_document_ingestor, build_vision_provider
from job_engine.multimodal.paths import resolve_cli_input
from job_engine.ops.report import render_soak_json, render_soak_markdown
from job_engine.ops.soak import run_soak
from job_engine.orchestration.daily_pipeline import default_run_id
from job_engine.orchestration.errors import SimulatedCrash, WorkflowNotFoundError
from job_engine.orchestration.factory import DEFAULT_STATE_DIR, build_cli_pipeline
from job_engine.orchestration.file_runtime import DailyRuntimeSnapshot
from job_engine.orchestration.models import CrashPlan
from job_engine.orchestration.paths import resolve_state_dir, validate_run_id
from job_engine.product.demo import build_offline_demo_workspace, seed_demo_workspace
from job_engine.product.report import render_demo_markdown
from job_engine.prompts.registry import default_prompt_registry
from job_engine.search.factory import build_embedding_provider, build_search_index
from job_engine.search.models import RetrievalMode
from job_engine.search.service import SearchService
from job_engine.voice.factory import (
    build_interview_simulator,
    build_stt_provider,
    build_tts_provider,
)
from job_engine.voice.simulator import encode_candidate_wav


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="job-engine",
        description="Job Search AI Engine — Modules 0-13 CLI",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    ingest = sub.add_parser("ingest", help="Run the multi-source ingestion pipeline")
    ingest.add_argument(
        "--mode",
        choices=("fixture", "live"),
        default="fixture",
        help="fixture reads local payloads; live calls public job-board APIs",
    )
    ingest.add_argument(
        "--dry-run",
        action="store_true",
        help="Use an in-memory repository even if DATABASE_URL is set",
    )
    ingest.add_argument(
        "--apply-filters",
        action="store_true",
        help="Evaluate deterministic hard filters after ingestion",
    )
    ingest.add_argument(
        "--twice",
        action="store_true",
        help="Run ingestion twice to demonstrate idempotency",
    )

    sub.add_parser("serve", help="Start the FastAPI service")

    benchmark = sub.add_parser(
        "llm-benchmark",
        help="Compare model tiers on job-search tasks and emit a quantitative report",
    )
    benchmark.add_argument(
        "--mode",
        choices=("offline", "live"),
        default="offline",
        help="offline uses the deterministic mock; live calls a provider when keys are set",
    )
    benchmark.add_argument(
        "--provider",
        choices=("openai", "anthropic"),
        default="openai",
        help="Live provider to benchmark",
    )
    benchmark.add_argument(
        "--format",
        choices=("markdown", "json"),
        default="markdown",
        help="Report format written to stdout",
    )
    benchmark.add_argument(
        "--dry-run",
        action="store_true",
        help="Keep telemetry in memory even if DATABASE_URL is set",
    )

    extract = sub.add_parser(
        "extract-jobs",
        help="Extract validated job cards from ingested postings",
    )
    extract.add_argument(
        "--mode",
        choices=("fixture", "offline", "live"),
        default="fixture",
        help="fixture/offline use the deterministic mock; live calls a provider",
    )
    extract.add_argument(
        "--prompt-version",
        default=None,
        help="Prompt registry id such as job_extraction/v1",
    )
    extract.add_argument(
        "--model",
        default=None,
        help="Model name recorded on each JobCard",
    )
    extract.add_argument(
        "--dry-run",
        action="store_true",
        help="Use in-memory repositories even if DATABASE_URL is set",
    )
    extract.add_argument(
        "--apply-filters",
        action="store_true",
        help="Re-evaluate hard filters using extracted JobCard fields",
    )
    extract.add_argument(
        "--skip-ingest",
        action="store_true",
        help="Extract already stored jobs without running fixture ingestion first",
    )

    evals = sub.add_parser(
        "run-evals",
        help="Run the golden eval suite and CI regression gate",
    )
    evals.add_argument(
        "--mode",
        choices=("offline", "live"),
        default="offline",
        help="offline uses the deterministic mock; live calls a provider when keys are set",
    )
    evals.add_argument(
        "--prompt-version",
        default=DEFAULT_EVAL_PROMPT_ID,
        help="Prompt registry id such as job_extraction/v2",
    )
    evals.add_argument(
        "--compare",
        nargs=2,
        metavar=("BASELINE", "CANDIDATE"),
        default=None,
        help="Compare two prompt versions side by side",
    )
    evals.add_argument(
        "--model",
        default=None,
        help="Model name used for extraction and judging",
    )
    evals.add_argument(
        "--format",
        choices=("markdown", "json"),
        default="markdown",
        help="Report format written to stdout",
    )
    evals.add_argument(
        "--dry-run",
        action="store_true",
        help="Keep telemetry in memory even if DATABASE_URL is set",
    )
    evals.add_argument(
        "--no-gate",
        action="store_true",
        help="Print the report without failing on threshold breaches",
    )

    rank = sub.add_parser("rank-jobs", help="Rank stored postings against the candidate profile")
    rank.add_argument(
        "--mode",
        choices=("fixture", "stored"),
        default="fixture",
        help="fixture ingests local payloads first; stored ranks jobs already in the repository",
    )
    rank.add_argument(
        "--search-mode",
        choices=("keyword", "vector", "hybrid"),
        default="hybrid",
        help="Retrieval mode used before optional reranking",
    )
    rank.add_argument("--top-k", type=int, default=10, help="Number of ranked jobs to return")
    rank.add_argument(
        "--apply-hard-filters",
        action="store_true",
        default=True,
        help="Pre-filter postings with Module 0 hard filters",
    )
    rank.add_argument(
        "--no-hard-filters",
        action="store_false",
        dest="apply_hard_filters",
        help="Rank every stored posting without hard-filter pre-filtering",
    )
    rank.add_argument(
        "--no-rerank",
        action="store_true",
        help="Return retrieval order without profile-fit reranking",
    )
    rank.add_argument(
        "--dry-run",
        action="store_true",
        help="Use an in-memory repository even if DATABASE_URL is set",
    )
    rank.add_argument("--query", default=None, help="Optional query override")

    retrieval = sub.add_parser(
        "eval-retrieval",
        help="Compare keyword, vector, hybrid, and hybrid+rerank retrieval metrics",
    )
    retrieval.add_argument(
        "--format",
        choices=("markdown", "json"),
        default="markdown",
        help="Report format written to stdout",
    )
    retrieval.add_argument(
        "--no-gate",
        action="store_true",
        help="Print the report without failing when hybrid does not beat keyword",
    )

    faithfulness = sub.add_parser(
        "eval-faithfulness",
        help="Verify grounded application packages and catch fabricated claims",
    )
    faithfulness.add_argument(
        "--format",
        choices=("markdown", "json"),
        default="markdown",
        help="Report format written to stdout",
    )
    faithfulness.add_argument(
        "--no-gate",
        action="store_true",
        help="Print the report without failing on unsupported claims",
    )

    research = sub.add_parser(
        "research-company",
        help="Research a company with the framework-free agent and print a cited report",
    )
    research.add_argument("company_name", help="Company name to research")
    research.add_argument(
        "--mode",
        choices=("fixture", "live"),
        default="fixture",
        help="fixture uses offline company records; live uses public HTTP sources",
    )
    research.add_argument("--max-steps", type=int, default=None, help="Hard step limit")
    research.add_argument(
        "--max-cost-usd",
        type=Decimal,
        default=None,
        help="Hard LLM spend budget in USD",
    )
    research.add_argument(
        "--dry-run",
        action="store_true",
        help="Use in-memory repositories even if DATABASE_URL is set",
    )

    trajectories = sub.add_parser(
        "eval-trajectories",
        help="Evaluate company-research trajectories, citations, and guardrails",
    )
    trajectories.add_argument(
        "--format",
        choices=("markdown", "json"),
        default="markdown",
        help="Report format written to stdout",
    )
    trajectories.add_argument(
        "--no-gate",
        action="store_true",
        help="Print the report without failing on trajectory regressions",
    )

    redteam = sub.add_parser(
        "eval-redteam",
        help="Run the Module 10 adversarial job-posting battery and OWASP LLM guards",
    )
    redteam.add_argument(
        "--format",
        choices=("markdown", "json"),
        default="markdown",
        help="Report format written to stdout",
    )
    redteam.add_argument(
        "--no-gate",
        action="store_true",
        help="Print the report without failing when an attack succeeds",
    )

    mcp_serve = sub.add_parser("mcp-serve", help="Start the stateless MCP server")
    mcp_serve.add_argument(
        "--transport",
        choices=("http", "stdio"),
        default="http",
        help="http mounts Streamable HTTP on FastAPI; stdio uses newline-delimited JSON-RPC",
    )
    mcp_serve.add_argument(
        "--dry-run",
        action="store_true",
        help="Use in-memory repositories even if DATABASE_URL is set",
    )
    mcp_serve.add_argument(
        "--seed-fixtures",
        action="store_true",
        help="Ingest fixture postings before serving MCP requests",
    )

    mcp_inspect = sub.add_parser(
        "mcp-inspect",
        help="Run an end-to-end MCP client session and print a summary",
    )
    mcp_inspect.add_argument(
        "--url",
        default=None,
        help="Optional Streamable HTTP base URL such as http://127.0.0.1:8000",
    )
    mcp_inspect.add_argument(
        "--dry-run",
        action="store_true",
        default=True,
        help="Inspect an in-process fixture server when --url is omitted",
    )
    mcp_inspect.add_argument(
        "--format",
        choices=("markdown", "json"),
        default="markdown",
        help="Summary format written to stdout",
    )

    daily = sub.add_parser("run-daily", help="Run the durable daily job-search pipeline")
    daily.add_argument("--run-id", default=None, help="Stable run identifier for idempotent start")
    daily.add_argument(
        "--mode",
        choices=("fixture", "live"),
        default="fixture",
        help="fixture uses local payloads; live calls public job-board APIs",
    )
    daily.add_argument("--top-k", type=int, default=5, help="Ranked jobs to research and draft")
    daily.add_argument(
        "--crash-after-node",
        default=None,
        help="Deterministically crash after a node such as extract_cards",
    )
    daily.add_argument(
        "--crash-after-research-items",
        type=int,
        default=None,
        help="Crash after N researched companies to prove per-item resume",
    )
    daily.add_argument(
        "--dry-run",
        action="store_true",
        help="Use file-backed fixture stores even if DATABASE_URL is set",
    )
    daily.add_argument(
        "--state-dir",
        default=None,
        help="Directory for dry-run checkpoints and runtime snapshots",
    )

    resume = sub.add_parser("resume-daily", help="Resume a crashed or paused daily workflow")
    resume.add_argument("--run-id", required=True, help="Run identifier to resume")
    resume.add_argument(
        "--dry-run",
        action="store_true",
        help="Use file-backed fixture stores even if DATABASE_URL is set",
    )
    resume.add_argument(
        "--state-dir",
        default=None,
        help="Directory for dry-run checkpoints and runtime snapshots",
    )

    multimodal = sub.add_parser(
        "ingest-multimodal",
        help="Ingest a PDF or image job posting and extract a JobCard",
    )
    multimodal.add_argument("file", help="Path to a PDF, PNG, JPEG, or WEBP job posting")
    multimodal.add_argument(
        "--vision-detail",
        choices=("low", "high"),
        default="low",
        help="Vision resolution tier used when native PDF text is missing",
    )
    multimodal.add_argument(
        "--dry-run",
        action="store_true",
        help="Use in-memory repositories even if DATABASE_URL is set",
    )

    interview = sub.add_parser(
        "simulate-interview",
        help="Run a simulated voice interview against a stored job posting",
    )
    interview.add_argument("--job-id", required=True, help="Public job id '<source>:<external_id>'")
    interview.add_argument(
        "--scripted",
        action="store_true",
        help="Answer with canned WAV responses instead of interactive stdin",
    )
    interview.add_argument(
        "--dry-run",
        action="store_true",
        help="Use in-memory repositories even if DATABASE_URL is set",
    )
    interview.add_argument(
        "--ingest-multimodal-fixture",
        action="store_true",
        help="Ingest the sample PDF fixture before starting the interview",
    )

    soak = sub.add_parser(
        "simulate-soak",
        help="Run an unattended N-day production soak simulation",
    )
    soak.add_argument("--days", type=int, default=14, help="Number of simulated days")
    soak.add_argument(
        "--format",
        choices=("markdown", "json"),
        default="markdown",
        help="Report format written to stdout",
    )

    ops_report = sub.add_parser(
        "ops-report",
        help="Run the unattended soak and print cost, latency, cache, and alert status",
    )
    ops_report.add_argument("--days", type=int, default=14, help="Number of simulated days")
    ops_report.add_argument(
        "--format",
        choices=("markdown", "json"),
        default="markdown",
        help="Report format written to stdout",
    )

    demo = sub.add_parser(
        "demo",
        help="Run the one-command fictional demo with zero API keys",
    )
    demo.add_argument(
        "--format",
        choices=("markdown", "json"),
        default="markdown",
        help="Summary format written to stdout",
    )

    prepare = sub.add_parser(
        "prepare-finetune-data",
        help="Export stratified SFT JSONL splits and dataset quality stats",
    )
    prepare.add_argument(
        "--output-dir",
        default=None,
        help="Directory for train/val/test JSONL exports",
    )
    prepare.add_argument(
        "--format",
        choices=("markdown", "json"),
        default="markdown",
        help="Stats format written to stdout",
    )

    finetune_eval = sub.add_parser(
        "eval-finetune",
        help="Train the distilled classifier and benchmark it against job_extraction/v2",
    )
    finetune_eval.add_argument(
        "--format",
        choices=("markdown", "json"),
        default="markdown",
        help="Report format written to stdout",
    )
    return parser


async def _repository_from_settings(dry_run: bool) -> tuple[JobRepository, Any]:
    settings = get_settings()
    if dry_run or not settings.database_url:
        return InMemoryJobRepository(), None
    pool = await create_pool(settings.database_url)
    await apply_migrations(pool)
    return PostgresJobRepository(pool), pool


async def _stores_from_settings(
    dry_run: bool,
) -> tuple[JobRepository, JobCardRepository, TelemetryRepository, Any]:
    settings = get_settings()
    if dry_run or not settings.database_url:
        return (
            InMemoryJobRepository(),
            InMemoryJobCardRepository(),
            InMemoryTelemetryRepository(),
            None,
        )
    pool = await create_pool(settings.database_url)
    await apply_migrations(pool)
    return (
        PostgresJobRepository(pool),
        PostgresJobCardRepository(pool),
        PostgresTelemetryRepository(pool),
        pool,
    )


async def _telemetry_from_settings(
    dry_run: bool,
) -> tuple[TelemetryRepository, Any]:
    settings = get_settings()
    if dry_run or not settings.database_url:
        return InMemoryTelemetryRepository(), None
    pool = await create_pool(settings.database_url)
    await apply_migrations(pool)
    return PostgresTelemetryRepository(pool), pool


async def run_ingest(args: argparse.Namespace) -> int:
    settings = get_settings()
    configure_logging(settings.log_level)
    repository, pool = await _repository_from_settings(args.dry_run)
    connectors, client = build_connectors(settings, mode=args.mode)
    try:
        pipeline = IngestPipeline(connectors, repository)
        first = await pipeline.run()
        payload: dict[str, Any] = {"run_1": first.model_dump(mode="json")}
        if args.twice:
            second = await pipeline.run()
            payload["run_2"] = second.model_dump(mode="json")
            payload["idempotent"] = second.inserted == 0
        if args.apply_filters:
            engine = HardFilterEngine(default_profile(settings))
            jobs = await repository.list_jobs(JobListFilters(limit=500))
            evaluated = [
                {
                    "source": job.source,
                    "external_id": job.external_id,
                    "title": job.title,
                    "result": engine.evaluate(job).model_dump(),
                }
                for job in jobs
            ]
            payload["filters"] = evaluated
        print(json.dumps(payload, indent=2, default=str))
        return 0 if not first.errors else 1
    finally:
        if client is not None:
            await client.aclose()
        if pool is not None:
            await pool.close()


async def run_llm_benchmark(args: argparse.Namespace) -> int:
    settings = get_settings()
    configure_logging(settings.log_level)
    telemetry, pool = await _telemetry_from_settings(args.dry_run)
    try:
        report = await _execute_benchmark(settings, telemetry, args)
        if args.format == "json":
            print(json.dumps(report.model_dump(mode="json"), indent=2, default=str))
        else:
            print(render_markdown(report))
        successes = int(report.totals.get("success_count") or 0)
        return 0 if successes == len(report.runs) else 1
    finally:
        if pool is not None:
            await pool.close()


async def _execute_benchmark(
    settings: Settings,
    telemetry: TelemetryRepository,
    args: argparse.Namespace,
) -> BenchmarkReport:
    if args.mode == "offline":
        partials: list[BenchmarkReport] = []
        for model in OFFLINE_MODELS:
            client = InstrumentedLLMClient(
                build_offline_mock(model),
                telemetry,
                max_attempts=1,
            )
            partials.append(await run_benchmark(client, mode="offline", models=(model,), repeats=1))
            await client.aclose()
        return merge_reports("offline", partials)

    models = LIVE_OPENAI_MODELS if args.provider == "openai" else LIVE_ANTHROPIC_MODELS
    client = build_llm_client(settings, telemetry, mode=args.provider)
    try:
        return await run_benchmark(client, mode="live", models=models, repeats=1)
    finally:
        await client.aclose()


async def run_extract_jobs(args: argparse.Namespace) -> int:
    settings = get_settings()
    configure_logging(settings.log_level)
    jobs, cards, telemetry, pool = await _stores_from_settings(args.dry_run)
    extract_mode = args.mode
    if args.mode == "live":
        extract_mode = (
            settings.llm_provider if settings.llm_provider in {"openai", "anthropic"} else "openai"
        )
    elif args.mode in {"fixture", "offline"}:
        extract_mode = "fixture"
    client = build_extraction_client(settings, telemetry, mode=extract_mode)
    try:
        if args.mode == "fixture" and not args.skip_ingest:
            connectors, http_client = build_connectors(settings, mode="fixture")
            try:
                await IngestPipeline(connectors, jobs).run()
            finally:
                if http_client is not None:
                    await http_client.aclose()
        prompt_version = args.prompt_version or settings.extraction_prompt_version
        model = args.model or settings.llm_default_model
        extractor = JobCardExtractor(
            client,
            default_prompt_registry(),
            default_model=model,
            max_repair_retries=settings.extraction_max_repair_retries,
        )
        service = ExtractionService(
            extractor,
            jobs,
            cards,
            filter_engine=HardFilterEngine(default_profile(settings)),
        )
        report = await service.run(
            prompt_version=prompt_version,
            model=model,
            apply_filters=args.apply_filters,
        )
        print(json.dumps(report.model_dump(mode="json"), indent=2, default=str))
        return 0 if report.failed == 0 else 1
    finally:
        await client.aclose()
        if pool is not None:
            await pool.close()


async def run_eval_suite(args: argparse.Namespace) -> int:
    settings = get_settings()
    configure_logging(settings.log_level)
    telemetry, pool = await _telemetry_from_settings(args.dry_run)
    apply_gate = not args.no_gate
    try:
        if args.compare:
            comparison = await compare_prompts(
                args.compare[0],
                args.compare[1],
                mode=args.mode,
                model=args.model,
                settings=settings,
                apply_gate=apply_gate,
            )
            if args.format == "json":
                print(json.dumps(comparison.model_dump(mode="json"), indent=2, default=str))
            else:
                print(render_compare_markdown(comparison))
                print(render_eval_markdown(comparison.candidate))
            if apply_gate and not comparison.candidate.gate_passed:
                return 1
            return 0
        result = await run_evals(
            prompt_version=args.prompt_version,
            mode=args.mode,
            model=args.model,
            settings=settings,
            telemetry=telemetry,
            apply_gate=apply_gate,
        )
        if args.format == "json":
            print(json.dumps(result.model_dump(mode="json"), indent=2, default=str))
        else:
            print(render_eval_markdown(result))
        if apply_gate and not result.gate_passed:
            return 1
        return 0
    finally:
        if pool is not None:
            await pool.close()


async def run_rank_jobs(args: argparse.Namespace) -> int:
    settings = get_settings()
    configure_logging(settings.log_level)
    repository, pool = await _repository_from_settings(args.dry_run)
    embedder = build_embedding_provider(settings)
    try:
        if args.mode == "fixture":
            connectors, client = build_connectors(settings, mode="fixture")
            try:
                await IngestPipeline(connectors, repository).run()
            finally:
                if client is not None:
                    await client.aclose()
        index = build_search_index(settings, embedder, pool=pool)
        service = SearchService(
            repository,
            embedder,
            index,
            filter_engine=HardFilterEngine(default_profile(settings)),
        )
        search_mode: RetrievalMode = args.search_mode
        results = await service.ranked_search(
            mode=search_mode,
            top_k=args.top_k,
            apply_hard_filters=args.apply_hard_filters,
            rerank=not args.no_rerank,
            query=args.query,
        )
        payload = {
            "search_mode": search_mode,
            "top_k": args.top_k,
            "apply_hard_filters": args.apply_hard_filters,
            "rerank": not args.no_rerank,
            "results": [item.model_dump(mode="json") for item in results],
        }
        print(json.dumps(payload, indent=2, default=str))
        return 0
    finally:
        await embedder.aclose()
        if pool is not None:
            await pool.close()


async def run_eval_retrieval(args: argparse.Namespace) -> int:
    result = await run_retrieval_eval()
    if args.format == "json":
        print(json.dumps(result.model_dump(mode="json"), indent=2, default=str))
    else:
        print(render_retrieval_markdown(result))
    if args.no_gate:
        return 0
    if result.hybrid_beats_keyword and result.hybrid_rerank_beats_keyword:
        return 0
    return 1


async def run_research_company(args: argparse.Namespace) -> int:
    settings = get_settings()
    configure_logging(settings.log_level)
    telemetry, pool = await _telemetry_from_settings(args.dry_run)
    repository = (
        InMemoryCompanyResearchRepository()
        if pool is None
        else PostgresCompanyResearchRepository(pool)
    )
    client_mode = "offline" if args.mode == "fixture" else settings.llm_provider
    client = build_research_client(settings, telemetry, mode=client_mode)
    try:
        service = CompanyResearchService(settings, client, repository)
        report = await service.research(
            args.company_name,
            source_mode=args.mode,
            max_steps=args.max_steps,
            max_cost_usd=args.max_cost_usd,
        )
        print(json.dumps(report.model_dump(mode="json"), indent=2, default=str))
        return 0
    finally:
        await client.aclose()
        if pool is not None:
            await pool.close()


async def run_eval_trajectories(args: argparse.Namespace) -> int:
    result = await run_trajectory_eval()
    if args.format == "json":
        print(json.dumps(result.model_dump(mode="json"), indent=2, default=str))
    else:
        print(render_trajectory_markdown(result))
    if args.no_gate:
        return 0
    return 0 if result.gate_passed else 1


async def run_eval_redteam(args: argparse.Namespace) -> int:
    settings = get_settings()
    configure_logging(settings.log_level)
    result = await run_redteam_eval(settings=settings)
    if args.format == "json":
        print(json.dumps(result.model_dump(mode="json"), indent=2, default=str))
    else:
        print(render_redteam_markdown(result))
    if args.no_gate:
        return 0
    return 0 if result.gate_passed else 1


async def run_mcp_serve(args: argparse.Namespace) -> int:
    settings = get_settings()
    configure_logging(settings.log_level)
    if args.transport == "http":
        from job_engine.api.app import run

        run()
        return 0
    runtime = await build_mcp_runtime(
        settings,
        dry_run=args.dry_run or not settings.database_url,
        seed_fixtures=args.seed_fixtures or args.dry_run or not settings.database_url,
    )
    try:
        await serve_stdio(runtime, settings)
        return 0
    finally:
        await runtime.aclose()


async def run_mcp_inspect(args: argparse.Namespace) -> int:
    settings = get_settings()
    configure_logging(settings.log_level)
    token = settings.mcp_auth_token
    if args.url:
        report = await inspect_http(settings, base_url=args.url, token=token)
    else:
        report = await inspect_in_process(settings, dry_run=True, token=token)
    if args.format == "json":
        print(json.dumps(report, indent=2, default=str))
    else:
        print(render_inspect_summary(report))
    tools = report.get("tools") or []
    return 0 if "search_jobs" in tools and report.get("search_error") is False else 1


def _state_dir(args: argparse.Namespace, settings: Settings) -> Path:
    if args.state_dir:
        return resolve_state_dir(Path(args.state_dir))
    return resolve_state_dir(settings.daily_state_dir or DEFAULT_STATE_DIR)


async def run_daily_pipeline(args: argparse.Namespace) -> int:
    settings = get_settings()
    configure_logging(settings.log_level)
    crash_plan = CrashPlan(
        after_node=args.crash_after_node,
        after_research_items=args.crash_after_research_items,
    )
    dry_run = bool(args.dry_run or not settings.database_url)
    try:
        state_dir = _state_dir(args, settings)
        run_id = validate_run_id(args.run_id or default_run_id())
    except ValueError as exc:
        print(json.dumps({"error": str(exc)}, indent=2))
        return 1
    pipeline, ctx, client, pool = await build_cli_pipeline(
        settings,
        dry_run=dry_run,
        crash_plan=crash_plan,
        state_dir=state_dir,
    )
    snapshot = DailyRuntimeSnapshot(state_dir) if dry_run else None
    try:
        if snapshot is not None:
            await snapshot.restore(ctx)
        state = await pipeline.start(run_id=run_id, mode=args.mode, top_k=args.top_k)
        payload = (await pipeline.describe(state.run_id)).model_dump(mode="json")
        print(json.dumps(payload, indent=2, default=str))
        return 0 if state.status in {"awaiting_approval", "completed"} else 1
    except SimulatedCrash as exc:
        try:
            payload = (await pipeline.describe(run_id)).model_dump(mode="json")
            print(json.dumps(payload, indent=2, default=str))
        except WorkflowNotFoundError:
            print(json.dumps({"error": str(exc)}, indent=2))
        return 2
    finally:
        if snapshot is not None:
            await snapshot.persist(ctx)
        await client.aclose()
        if pool is not None:
            await pool.close()


async def resume_daily_pipeline(args: argparse.Namespace) -> int:
    settings = get_settings()
    configure_logging(settings.log_level)
    dry_run = bool(args.dry_run or not settings.database_url)
    try:
        state_dir = _state_dir(args, settings)
        run_id = validate_run_id(args.run_id)
    except ValueError as exc:
        print(json.dumps({"error": str(exc)}, indent=2))
        return 1
    pipeline, ctx, client, pool = await build_cli_pipeline(
        settings,
        dry_run=dry_run,
        state_dir=state_dir,
    )
    snapshot = DailyRuntimeSnapshot(state_dir) if dry_run else None
    try:
        if snapshot is not None:
            await snapshot.restore(ctx)
        state = await pipeline.resume(run_id)
        payload = (await pipeline.describe(state.run_id)).model_dump(mode="json")
        print(json.dumps(payload, indent=2, default=str))
        return 0 if state.status in {"awaiting_approval", "completed"} else 1
    except WorkflowNotFoundError:
        print(json.dumps({"error": "workflow run not found", "run_id": run_id}, indent=2))
        return 1
    finally:
        if snapshot is not None:
            await snapshot.persist(ctx)
        await client.aclose()
        if pool is not None:
            await pool.close()


async def run_eval_faithfulness(args: argparse.Namespace) -> int:
    result = await run_faithfulness_eval()
    if args.format == "json":
        print(json.dumps(result.model_dump(mode="json"), indent=2, default=str))
    else:
        print(render_faithfulness_markdown(result))
    if args.no_gate:
        return 0
    return 0 if result.gate_passed else 1


SCRIPTED_ANSWERS = (
    (
        "I owned the NestJS wallet API at Northwind Payments. We posted balances in "
        "PostgreSQL, cached hot reads in Redis, and sustained 12000 TPS with 40ms p99."
    ),
    (
        "I used Python and Django with PostgreSQL for reconciliation at Andes Ledger, "
        "and later NestJS services. FastAPI is the stack I would use for this posting."
    ),
    (
        "On the settlement pipeline we processed 3.2 million events per day on SQS "
        "with no duplicate ledger posts after consumer retries."
    ),
    (
        "For a ledger API I would keep balanced journals strongly consistent in "
        "PostgreSQL and push fan-out work to queues so p99 latency stays bounded."
    ),
    (
        "I added a Redis rate limiter after a payroll spike. The change protected "
        "the wallet API without dropping successful payment intents."
    ),
)


async def run_ingest_multimodal(args: argparse.Namespace) -> int:
    settings = get_settings()
    configure_logging(settings.log_level)
    jobs, cards, telemetry, pool = await _stores_from_settings(args.dry_run)
    vision = build_vision_provider(settings, mode="fixture")
    client = build_research_client(settings, telemetry, mode="fixture")
    try:
        path = resolve_cli_input(args.file)
        ingestor = build_document_ingestor(
            settings,
            vision=vision,
            jobs=jobs,
            cards=cards,
            llm_client=client,
            telemetry=telemetry,
        )
        result = await ingestor.ingest_path(path, detail=args.vision_detail, apply_filters=True)
        print(json.dumps(result.model_dump(mode="json"), indent=2, default=str))
        return 0
    except (MultimodalError, ValueError) as exc:
        print(json.dumps({"error": str(exc)}, indent=2))
        return 1
    finally:
        await vision.aclose()
        await client.aclose()
        if pool is not None:
            await pool.close()


async def run_simulate_interview(args: argparse.Namespace) -> int:
    settings = get_settings()
    configure_logging(settings.log_level)
    jobs, cards, telemetry, pool = await _stores_from_settings(args.dry_run)
    sessions: InMemoryInterviewRepository | PostgresInterviewRepository = (
        InMemoryInterviewRepository() if pool is None else PostgresInterviewRepository(pool)
    )
    vision = build_vision_provider(settings, mode="fixture")
    stt = build_stt_provider(settings, mode="fixture")
    tts = build_tts_provider(settings, mode="fixture")
    client = build_research_client(settings, telemetry, mode="fixture")
    try:
        job_id = args.job_id
        if args.ingest_multimodal_fixture or job_id.startswith("multimodal_"):
            fixture = resolve_cli_input(Path("data/fixtures/multimodal/job_posting.pdf"))
            ingestor = build_document_ingestor(
                settings,
                vision=vision,
                jobs=jobs,
                cards=cards,
                llm_client=client,
                telemetry=telemetry,
            )
            ingested = await ingestor.ingest_path(fixture, apply_filters=True)
            if job_id.startswith("multimodal_"):
                job_id = ingested.job_posting_id
        elif await jobs.get_by_public_id(job_id) is None:
            connectors, http_client = build_connectors(settings, mode="fixture")
            try:
                await IngestPipeline(connectors, jobs).run()
            finally:
                if http_client is not None:
                    await http_client.aclose()
            extractor = JobCardExtractor(
                client,
                default_prompt_registry(),
                default_model=settings.llm_default_model,
                max_repair_retries=settings.extraction_max_repair_retries,
            )
            await ExtractionService(extractor, jobs, cards).extract_posting(
                await _require_cli_job(jobs, job_id),
                prompt_version=settings.extraction_prompt_version,
                model=settings.llm_default_model,
            )
        simulator = build_interview_simulator(
            settings,
            jobs=jobs,
            cards=cards,
            sessions=sessions,
            llm_client=client,
            stt=stt,
            tts=tts,
            mode="fixture",
        )
        started = await simulator.start(job_id, include_audio=True)
        print(json.dumps({"event": "start", **started.model_dump(mode="json")}, default=str))
        session = await simulator.get_session(started.session_id)
        answers = list(SCRIPTED_ANSWERS[: len(session.plan.questions)])
        if not args.scripted:
            answers = _read_interactive_answers(len(session.plan.questions), started.question)
        turn_rows: list[dict[str, Any]] = []
        for index, answer in enumerate(answers):
            wav = encode_candidate_wav(answer)
            interrupted = index == 1
            result = await simulator.submit_turn(
                started.session_id,
                audio_wav=wav,
                interrupted=interrupted,
                barge_in_at_ms=350.0 if interrupted else None,
                include_audio=True,
            )
            turn_rows.append(result.latency.model_dump(mode="json"))
            print(json.dumps({"event": "turn", **result.model_dump(mode="json")}, default=str))
            if result.done:
                break
        feedback = await simulator.finish(started.session_id)
        final_session = await simulator.get_session(started.session_id)
        payload = {
            "feedback": feedback.model_dump(mode="json"),
            "latency_cost_table": turn_rows,
            "session": final_session.model_dump(mode="json"),
        }
        print(json.dumps(payload, indent=2, default=str))
        return 0
    except Exception as exc:
        print(json.dumps({"error": str(exc)}, indent=2))
        return 1
    finally:
        await vision.aclose()
        await stt.aclose()
        await tts.aclose()
        await client.aclose()
        if pool is not None:
            await pool.close()


async def _require_cli_job(jobs: JobRepository, job_id: str) -> Any:
    job = await jobs.get_by_public_id(job_id)
    if job is None:
        raise ValueError(f"job posting not found: {job_id}")
    return job


def _read_interactive_answers(count: int, first_question: str) -> list[str]:
    print(first_question)
    answers: list[str] = []
    for index in range(count):
        raw = input(f"Answer {index + 1}/{count}: ").strip()
        answers.append(raw or "I would like to skip this question.")
    return answers


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "serve":
        from job_engine.api.app import run

        run()
        return
    if args.command == "llm-benchmark":
        raise SystemExit(asyncio.run(run_llm_benchmark(args)))
    if args.command == "extract-jobs":
        raise SystemExit(asyncio.run(run_extract_jobs(args)))
    if args.command == "run-evals":
        raise SystemExit(asyncio.run(run_eval_suite(args)))
    if args.command == "rank-jobs":
        raise SystemExit(asyncio.run(run_rank_jobs(args)))
    if args.command == "eval-retrieval":
        raise SystemExit(asyncio.run(run_eval_retrieval(args)))
    if args.command == "eval-faithfulness":
        raise SystemExit(asyncio.run(run_eval_faithfulness(args)))
    if args.command == "research-company":
        raise SystemExit(asyncio.run(run_research_company(args)))
    if args.command == "eval-trajectories":
        raise SystemExit(asyncio.run(run_eval_trajectories(args)))
    if args.command == "eval-redteam":
        raise SystemExit(asyncio.run(run_eval_redteam(args)))
    if args.command == "mcp-serve":
        raise SystemExit(asyncio.run(run_mcp_serve(args)))
    if args.command == "mcp-inspect":
        raise SystemExit(asyncio.run(run_mcp_inspect(args)))
    if args.command == "run-daily":
        raise SystemExit(asyncio.run(run_daily_pipeline(args)))
    if args.command == "resume-daily":
        raise SystemExit(asyncio.run(resume_daily_pipeline(args)))
    if args.command == "ingest-multimodal":
        raise SystemExit(asyncio.run(run_ingest_multimodal(args)))
    if args.command == "simulate-interview":
        raise SystemExit(asyncio.run(run_simulate_interview(args)))
    if args.command in {"ops-report", "simulate-soak"}:
        raise SystemExit(asyncio.run(run_ops_report(args)))
    if args.command == "prepare-finetune-data":
        raise SystemExit(run_prepare_finetune_data(args))
    if args.command == "eval-finetune":
        raise SystemExit(asyncio.run(run_eval_finetune(args)))
    if args.command == "demo":
        raise SystemExit(asyncio.run(run_demo(args)))
    raise SystemExit(asyncio.run(run_ingest(args)))


def benchmark_main(argv: list[str] | None = None) -> None:
    """Console script entrypoint for `llm-benchmark`."""
    main(["llm-benchmark", *(argv or [])])


def extract_main(argv: list[str] | None = None) -> None:
    """Console script entrypoint for `extract-jobs`."""
    main(["extract-jobs", *(argv or [])])


def evals_main(argv: list[str] | None = None) -> None:
    """Console script entrypoint for `run-evals`."""
    main(["run-evals", *(argv or [])])


def rank_main(argv: list[str] | None = None) -> None:
    """Console script entrypoint for `rank-jobs`."""
    main(["rank-jobs", *(argv or [])])


def retrieval_main(argv: list[str] | None = None) -> None:
    """Console script entrypoint for `eval-retrieval`."""
    main(["eval-retrieval", *(argv or [])])


def faithfulness_main(argv: list[str] | None = None) -> None:
    """Console script entrypoint for `eval-faithfulness`."""
    main(["eval-faithfulness", *(argv or [])])


def research_main(argv: list[str] | None = None) -> None:
    """Console script entrypoint for `research-company`."""
    main(["research-company", *(argv or [])])


def trajectories_main(argv: list[str] | None = None) -> None:
    """Console script entrypoint for `eval-trajectories`."""
    main(["eval-trajectories", *(argv or [])])


def redteam_main(argv: list[str] | None = None) -> None:
    """Console script entrypoint for `eval-redteam`."""
    main(["eval-redteam", *(argv or [])])


def mcp_serve_main(argv: list[str] | None = None) -> None:
    """Console script entrypoint for `mcp-serve`."""
    main(["mcp-serve", *(argv or [])])


def mcp_inspect_main(argv: list[str] | None = None) -> None:
    """Console script entrypoint for `mcp-inspect`."""
    main(["mcp-inspect", *(argv or [])])


def run_daily_main(argv: list[str] | None = None) -> None:
    """Console script entrypoint for `run-daily`."""
    main(["run-daily", *(argv or [])])


def resume_daily_main(argv: list[str] | None = None) -> None:
    """Console script entrypoint for `resume-daily`."""
    main(["resume-daily", *(argv or [])])


def ingest_multimodal_main(argv: list[str] | None = None) -> None:
    """Console script entrypoint for `ingest-multimodal`."""
    main(["ingest-multimodal", *(argv or [])])


def simulate_interview_main(argv: list[str] | None = None) -> None:
    """Console script entrypoint for `simulate-interview`."""
    main(["simulate-interview", *(argv or [])])


def ops_report_main(argv: list[str] | None = None) -> None:
    """Console script entrypoint for `ops-report`."""
    main(["ops-report", *(argv or [])])


def prepare_finetune_main(argv: list[str] | None = None) -> None:
    """Console script entrypoint for `prepare-finetune-data`."""
    main(["prepare-finetune-data", *(argv or [])])


def eval_finetune_main(argv: list[str] | None = None) -> None:
    """Console script entrypoint for `eval-finetune`."""
    main(["eval-finetune", *(argv or [])])


def demo_main(argv: list[str] | None = None) -> None:
    """Console script entrypoint for `demo`."""
    main(["demo", *(argv or [])])


def run_prepare_finetune_data(args: argparse.Namespace) -> int:
    """Export stratified distillation splits and print quality stats."""
    bundle = prepare_finetune_dataset()
    export_finetune_dataset(bundle, args.output_dir)
    if args.format == "json":
        print(bundle.stats.model_dump_json(indent=2))
    else:
        print(render_dataset_markdown(bundle.stats), end="")
    if bundle.stats.leakage_count:
        return 1
    return 0


async def run_eval_finetune(args: argparse.Namespace) -> int:
    """Train the small classifier and print the 3-way benchmark table."""
    report = await run_finetune_benchmark()
    if args.format == "json":
        print(render_finetune_json(report))
    else:
        print(render_finetune_markdown(report), end="")
    classifier = next(row for row in report.strategies if row.strategy == "small_tuned_classifier")
    prompt = next(row for row in report.strategies if row.strategy == "best_prompt_api")
    hybrid = next(row for row in report.strategies if row.strategy == "hybrid_cascade")
    quality_ok = classifier.accuracy >= 0.75 and classifier.macro_f1 >= 0.70
    cheaper = classifier.cost_per_1000_usd < prompt.cost_per_1000_usd
    hybrid_ok = hybrid.macro_f1 + 1e-12 >= classifier.macro_f1
    if not (quality_ok and cheaper and hybrid_ok and report.dataset.leakage_count == 0):
        return 1
    return 0


async def run_demo(args: argparse.Namespace) -> int:
    """Seed the fictional demo workspace and print a portfolio summary."""
    settings = get_settings()
    configure_logging(settings.log_level)
    workspace, client, embedder = await build_offline_demo_workspace(settings)
    try:
        summary = await seed_demo_workspace(workspace)
        if args.format == "json":
            print(json.dumps(summary.model_dump(mode="json"), indent=2, default=str))
        else:
            print(render_demo_markdown(summary), end="")
        if summary.jobs_ingested == 0 or not summary.redteam_gate_passed or summary.sent:
            return 1
        return 0
    finally:
        await client.aclose()
        await embedder.aclose()


async def run_ops_report(args: argparse.Namespace) -> int:
    """Run the soak harness and print the production report."""
    report = await run_soak(days=args.days)
    if args.format == "json":
        print(render_soak_json(report))
    else:
        print(render_soak_markdown(report), end="")
    if not report.unattended or report.cost_per_application_usd <= 0:
        return 1
    return 0


if __name__ == "__main__":
    main()
