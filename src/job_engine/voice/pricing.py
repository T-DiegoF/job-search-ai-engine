"""STT and TTS cost helpers for audio interview accounting."""

from __future__ import annotations

from decimal import Decimal

from job_engine.llm.pricing import quantize_usd

STT_USD_PER_MINUTE = Decimal("0.006")
TTS_USD_PER_MILLION_CHARS = Decimal("15.00")
MS_PER_MINUTE = Decimal("60000")
CHARS_PER_MILLION = Decimal("1000000")


def estimate_stt_cost_usd(duration_ms: float) -> Decimal:
    """Price speech-to-text from audio duration."""
    minutes = Decimal(str(duration_ms)) / MS_PER_MINUTE
    return quantize_usd(minutes * STT_USD_PER_MINUTE)


def estimate_tts_cost_usd(text: str) -> Decimal:
    """Price text-to-speech from spoken character count."""
    chars = Decimal(len(text))
    return quantize_usd((chars * TTS_USD_PER_MILLION_CHARS) / CHARS_PER_MILLION)
