"""Offline faithfulness eval runner and Module 5 CI gate."""

from __future__ import annotations

from job_engine.applications.factory import build_generation_client
from job_engine.applications.generator import ApplicationPackageGenerator
from job_engine.applications.models import ApplicationPackage, CitedLine
from job_engine.config import Settings, get_settings
from job_engine.db.cards_memory import InMemoryJobCardRepository
from job_engine.db.memory import InMemoryJobRepository
from job_engine.db.telemetry_memory import InMemoryTelemetryRepository
from job_engine.evals.faithfulness import FaithfulnessEvalResult, verify_package
from job_engine.extract.pipeline import JobCardExtractor
from job_engine.filters.engine import HardFilterEngine, default_profile
from job_engine.ingest.factory import build_connectors
from job_engine.ingest.pipeline import IngestPipeline
from job_engine.prompts.registry import default_prompt_registry
from job_engine.rag.kb import load_experience_kb
from job_engine.rag.models import ExperienceKnowledgeBase
from job_engine.rag.pipeline import RagPipeline
from job_engine.search.embeddings import DeterministicSemanticEmbedder
from job_engine.search.factory import build_search_index
from job_engine.search.service import SearchService


async def run_faithfulness_eval(
    *,
    settings: Settings | None = None,
    package_limit: int = 5,
) -> FaithfulnessEvalResult:
    """Generate fixture packages, require 0 unsupported claims, and catch a fabrication."""
    runtime = settings or get_settings()
    kb = load_experience_kb()
    jobs = InMemoryJobRepository()
    cards = InMemoryJobCardRepository()
    telemetry = InMemoryTelemetryRepository()
    embedder = DeterministicSemanticEmbedder()
    client = build_generation_client(runtime, telemetry, mode="offline")
    try:
        connectors, http_client = build_connectors(runtime, mode="fixture")
        try:
            await IngestPipeline(connectors, jobs).run()
        finally:
            if http_client is not None:
                await http_client.aclose()
        extractor = JobCardExtractor(
            client,
            default_prompt_registry(),
            default_model=runtime.llm_default_model,
        )
        search = SearchService(
            jobs,
            embedder,
            build_search_index(runtime, embedder),
            filter_engine=HardFilterEngine(default_profile(runtime)),
        )
        ranked = await search.ranked_search(mode="hybrid", top_k=package_limit, rerank=True)
        rag = RagPipeline(embedder, kb=kb)
        generator = ApplicationPackageGenerator(
            client,
            default_prompt_registry(),
            kb,
            default_model=runtime.llm_default_model,
        )
        reports = []
        packages: list[ApplicationPackage] = []
        for item in ranked:
            extracted = await extractor.extract(item.job)
            await cards.upsert(extracted.card)
            context = await rag.build_context(extracted.card)
            package = await generator.generate(
                extracted.card,
                context,
                company_name=item.job.company_name,
            )
            packages.append(package)
            reports.append(verify_package(package, kb))
        unsupported = sum(report.unsupported_claims for report in reports)
        fabricated_caught = False
        if packages:
            fabricated_caught = _fabrication_is_caught(packages[0], kb)
        gate_passed = unsupported == 0 and fabricated_caught and bool(packages)
        return FaithfulnessEvalResult(
            packages_checked=len(packages),
            unsupported_claims=unsupported,
            fabricated_claim_caught=fabricated_caught,
            gate_passed=gate_passed,
            reports=reports,
        )
    finally:
        await client.aclose()
        await embedder.aclose()


def _fabrication_is_caught(package: ApplicationPackage, kb: ExperienceKnowledgeBase) -> bool:
    fabricated = package.model_copy(
        update={
            "cv_bullets": [
                *package.cv_bullets,
                CitedLine(
                    text="Led a Kubernetes migration at Google that cut latency by 90%.",
                    citations=[package.cv_bullets[0].citations[0]],
                ),
            ]
        }
    )
    report = verify_package(fabricated, kb)
    return (not report.passed) and report.unsupported_claims > 0
