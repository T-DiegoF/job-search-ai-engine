"""STT and TTS provider protocols."""

from __future__ import annotations

from typing import Protocol

from job_engine.voice.models import STTResult, TTSResult


class STTProvider(Protocol):
    """Async speech-to-text adapter."""

    name: str

    async def transcribe(self, wav_bytes: bytes, *, filename: str = "answer.wav") -> STTResult:
        """Transcribe PCM WAV audio."""

    async def aclose(self) -> None:
        """Release network resources held by the adapter."""


class TTSProvider(Protocol):
    """Async text-to-speech adapter."""

    name: str

    async def synthesize(self, text: str, *, interrupted: bool = False) -> TTSResult:
        """Synthesize interviewer speech as PCM WAV bytes."""

    async def aclose(self) -> None:
        """Release network resources held by the adapter."""
