"""Build STT/TTS providers and the interview simulator from settings."""

from __future__ import annotations

from job_engine.config import Settings
from job_engine.db.cards import JobCardRepository
from job_engine.db.interviews import InterviewRepository
from job_engine.db.repository import JobRepository
from job_engine.llm.client import InstrumentedLLMClient
from job_engine.llm.errors import LLMError, LLMErrorType
from job_engine.voice.protocol import STTProvider, TTSProvider
from job_engine.voice.providers import (
    MockSTTProvider,
    MockTTSProvider,
    OpenAISTTProvider,
    OpenAITTSProvider,
)
from job_engine.voice.simulator import InterviewSimulator


def build_stt_provider(settings: Settings, *, mode: str | None = None) -> STTProvider:
    """Create an STT adapter. Offline mode never requires API keys."""
    provider_name = (mode or settings.llm_provider).lower()
    if provider_name in {"mock", "offline", "fixture"}:
        return MockSTTProvider(latency_ms=settings.llm_mock_latency_ms or 5.0)
    if provider_name == "openai":
        if not settings.openai_api_key:
            raise LLMError(LLMErrorType.AUTH_ERROR, "OPENAI_API_KEY is not set")
        return OpenAISTTProvider(
            settings.openai_api_key,
            timeout_seconds=settings.llm_timeout_seconds,
        )
    return MockSTTProvider()


def build_tts_provider(settings: Settings, *, mode: str | None = None) -> TTSProvider:
    """Create a TTS adapter. Offline mode never requires API keys."""
    provider_name = (mode or settings.llm_provider).lower()
    if provider_name in {"mock", "offline", "fixture"}:
        return MockTTSProvider(latency_ms=settings.llm_mock_latency_ms or 4.0)
    if provider_name == "openai":
        if not settings.openai_api_key:
            raise LLMError(LLMErrorType.AUTH_ERROR, "OPENAI_API_KEY is not set")
        return OpenAITTSProvider(
            settings.openai_api_key,
            timeout_seconds=settings.llm_timeout_seconds,
        )
    return MockTTSProvider()


def build_interview_simulator(
    settings: Settings,
    *,
    jobs: JobRepository,
    cards: JobCardRepository,
    sessions: InterviewRepository,
    llm_client: InstrumentedLLMClient,
    stt: STTProvider | None = None,
    tts: TTSProvider | None = None,
    mode: str | None = None,
) -> InterviewSimulator:
    """Wire the interview simulator to storage and speech providers."""
    return InterviewSimulator(
        jobs=jobs,
        cards=cards,
        sessions=sessions,
        llm_client=llm_client,
        stt=stt or build_stt_provider(settings, mode=mode),
        tts=tts or build_tts_provider(settings, mode=mode),
        model=settings.llm_default_model,
    )
