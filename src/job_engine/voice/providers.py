"""OpenAI-compatible STT/TTS adapters and deterministic offline mocks."""

from __future__ import annotations

import time

import httpx

from job_engine.llm.errors import LLMError, LLMErrorType
from job_engine.llm.providers.http import map_httpx_error, raise_for_provider_status
from job_engine.voice.audio import parse_wav, synthesize_wav
from job_engine.voice.models import STTResult, TTSResult
from job_engine.voice.pricing import estimate_stt_cost_usd, estimate_tts_cost_usd

OPENAI_STT_URL = "https://api.openai.com/v1/audio/transcriptions"
OPENAI_TTS_URL = "https://api.openai.com/v1/audio/speech"
MOCK_STT_MODEL = "mock-stt"
MOCK_TTS_MODEL = "mock-tts"
LIVE_STT_MODEL = "whisper-1"
LIVE_TTS_MODEL = "tts-1"


class MockSTTProvider:
    """Read real WAV metadata and the mock TTS comment for offline transcripts."""

    name = "mock"

    def __init__(self, *, latency_ms: float = 5.0) -> None:
        self._latency_ms = latency_ms

    async def transcribe(self, wav_bytes: bytes, *, filename: str = "answer.wav") -> STTResult:
        started = time.perf_counter()
        transcript, duration_ms = parse_wav(wav_bytes)
        if not transcript.strip():
            transcript = f"[unintelligible audio from {filename}]"
        latency_ms = max(self._latency_ms, (time.perf_counter() - started) * 1000)
        return STTResult(
            transcript=transcript.strip(),
            duration_ms=duration_ms,
            latency_ms=latency_ms,
            estimated_cost_usd=estimate_stt_cost_usd(duration_ms),
            provider=self.name,
            model=MOCK_STT_MODEL,
        )

    async def aclose(self) -> None:
        return None


class MockTTSProvider:
    """Generate valid PCM WAV bytes and store the spoken text in an INFO comment."""

    name = "mock"

    def __init__(self, *, latency_ms: float = 4.0) -> None:
        self._latency_ms = latency_ms

    async def synthesize(self, text: str, *, interrupted: bool = False) -> TTSResult:
        started = time.perf_counter()
        wav_bytes = synthesize_wav(text, interrupted=interrupted)
        _transcript, duration_ms = parse_wav(wav_bytes)
        latency_ms = max(self._latency_ms, (time.perf_counter() - started) * 1000)
        return TTSResult(
            wav_bytes=wav_bytes,
            duration_ms=duration_ms,
            latency_ms=latency_ms,
            estimated_cost_usd=estimate_tts_cost_usd(text),
            provider=self.name,
            model=MOCK_TTS_MODEL,
            truncated=interrupted,
        )

    async def aclose(self) -> None:
        return None


class OpenAISTTProvider:
    """OpenAI-compatible speech-to-text over multipart WAV upload."""

    name = "openai"

    def __init__(
        self,
        api_key: str,
        *,
        model: str = LIVE_STT_MODEL,
        timeout_seconds: float = 30.0,
        client: httpx.AsyncClient | None = None,
        base_url: str = OPENAI_STT_URL,
    ) -> None:
        if not api_key:
            raise LLMError(LLMErrorType.AUTH_ERROR, "OPENAI_API_KEY is required for STT")
        self._api_key = api_key
        self._model = model
        self._owns_client = client is None
        self._client = client or httpx.AsyncClient(timeout=httpx.Timeout(timeout_seconds))
        self._base_url = base_url

    async def transcribe(self, wav_bytes: bytes, *, filename: str = "answer.wav") -> STTResult:
        started = time.perf_counter()
        _ignored, duration_ms = parse_wav(wav_bytes)
        headers = {"Authorization": f"Bearer {self._api_key}"}
        files = {"file": (filename, wav_bytes, "audio/wav")}
        data = {"model": self._model}
        try:
            response = await self._client.post(
                self._base_url, headers=headers, files=files, data=data
            )
            raise_for_provider_status(response, provider=self.name)
            payload = response.json()
        except LLMError:
            raise
        except Exception as exc:
            raise map_httpx_error(exc, provider=self.name) from exc
        transcript = ""
        if isinstance(payload, dict):
            transcript = str(payload.get("text") or "")
        latency_ms = (time.perf_counter() - started) * 1000
        return STTResult(
            transcript=transcript.strip(),
            duration_ms=duration_ms,
            latency_ms=latency_ms,
            estimated_cost_usd=estimate_stt_cost_usd(duration_ms),
            provider=self.name,
            model=self._model,
        )

    async def aclose(self) -> None:
        if self._owns_client:
            await self._client.aclose()


class OpenAITTSProvider:
    """OpenAI-compatible text-to-speech that requests WAV audio."""

    name = "openai"

    def __init__(
        self,
        api_key: str,
        *,
        model: str = LIVE_TTS_MODEL,
        voice: str = "alloy",
        timeout_seconds: float = 30.0,
        client: httpx.AsyncClient | None = None,
        base_url: str = OPENAI_TTS_URL,
    ) -> None:
        if not api_key:
            raise LLMError(LLMErrorType.AUTH_ERROR, "OPENAI_API_KEY is required for TTS")
        self._api_key = api_key
        self._model = model
        self._voice = voice
        self._owns_client = client is None
        self._client = client or httpx.AsyncClient(timeout=httpx.Timeout(timeout_seconds))
        self._base_url = base_url

    async def synthesize(self, text: str, *, interrupted: bool = False) -> TTSResult:
        started = time.perf_counter()
        spoken = text if not interrupted else text[: max(1, len(text) // 3)]
        headers = {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
        }
        payload = {
            "model": self._model,
            "input": spoken,
            "voice": self._voice,
            "response_format": "wav",
        }
        try:
            response = await self._client.post(self._base_url, headers=headers, json=payload)
            raise_for_provider_status(response, provider=self.name)
            wav_bytes = response.content
        except LLMError:
            raise
        except Exception as exc:
            raise map_httpx_error(exc, provider=self.name) from exc
        _transcript, duration_ms = parse_wav(wav_bytes)
        latency_ms = (time.perf_counter() - started) * 1000
        return TTSResult(
            wav_bytes=wav_bytes,
            duration_ms=duration_ms,
            latency_ms=latency_ms,
            estimated_cost_usd=estimate_tts_cost_usd(spoken),
            provider=self.name,
            model=self._model,
            truncated=interrupted,
        )

    async def aclose(self) -> None:
        if self._owns_client:
            await self._client.aclose()
