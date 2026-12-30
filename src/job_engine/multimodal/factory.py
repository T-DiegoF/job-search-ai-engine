"""Build vision providers and document ingestors from settings."""

from __future__ import annotations

from job_engine.config import Settings
from job_engine.db.cards import JobCardRepository
from job_engine.db.repository import JobRepository
from job_engine.db.telemetry import TelemetryRepository
from job_engine.extract.pipeline import JobCardExtractor
from job_engine.filters.engine import HardFilterEngine, default_profile
from job_engine.llm.client import InstrumentedLLMClient
from job_engine.llm.errors import LLMError, LLMErrorType
from job_engine.multimodal.ingestor import DocumentIngestor
from job_engine.multimodal.protocol import VisionProvider
from job_engine.multimodal.providers import (
    DEFAULT_VISION_MODEL,
    LIVE_VISION_MODEL,
    MockVisionProvider,
    OpenAIVisionProvider,
)
from job_engine.prompts.registry import default_prompt_registry


def build_vision_provider(settings: Settings, *, mode: str | None = None) -> VisionProvider:
    """Create a vision adapter. Offline mode never requires API keys."""
    provider_name = (mode or settings.llm_provider).lower()
    if provider_name in {"mock", "offline", "fixture"}:
        return MockVisionProvider(
            model=DEFAULT_VISION_MODEL,
            latency_ms=settings.llm_mock_latency_ms or 6.0,
        )
    if provider_name == "openai":
        if not settings.openai_api_key:
            raise LLMError(LLMErrorType.AUTH_ERROR, "OPENAI_API_KEY is not set")
        return OpenAIVisionProvider(
            settings.openai_api_key,
            model=LIVE_VISION_MODEL,
            timeout_seconds=settings.llm_timeout_seconds,
        )
    return MockVisionProvider(model=DEFAULT_VISION_MODEL)


def build_document_ingestor(
    settings: Settings,
    *,
    vision: VisionProvider,
    jobs: JobRepository,
    cards: JobCardRepository,
    llm_client: InstrumentedLLMClient,
    telemetry: TelemetryRepository | None = None,
) -> DocumentIngestor:
    """Wire the multimodal ingestor to extraction, filters, and storage."""
    extractor = JobCardExtractor(
        llm_client,
        default_prompt_registry(),
        default_model=settings.llm_default_model,
        max_repair_retries=settings.extraction_max_repair_retries,
    )
    return DocumentIngestor(
        vision,
        jobs,
        cards,
        extractor,
        filter_engine=HardFilterEngine(default_profile(settings)),
        telemetry=telemetry,
        prompt_version=settings.extraction_prompt_version,
        model=settings.llm_default_model,
    )
