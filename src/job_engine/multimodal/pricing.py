"""Vision detail-tier token estimates and USD cost accounting."""

from __future__ import annotations

from decimal import Decimal

from job_engine.llm.models import TokenUsage
from job_engine.llm.pricing import estimate_cost_usd
from job_engine.multimodal.models import VisionDetail

LOW_DETAIL_TOKENS = 85
HIGH_DETAIL_BASE_TOKENS = 85
HIGH_DETAIL_TILE_TOKENS = 170
TILE_SIZE_PX = 512
DEFAULT_IMAGE_EDGE = 1024
VISION_OUTPUT_TOKENS_PER_CHAR = 4


def estimate_vision_prompt_tokens(
    *,
    detail: VisionDetail,
    width: int | None,
    height: int | None,
    prompt_chars: int,
) -> int:
    """Estimate image tokens for low vs high resolution plus the text prompt."""
    prompt_tokens = max(1, (prompt_chars + 3) // 4)
    if detail == "low":
        return LOW_DETAIL_TOKENS + prompt_tokens
    edge_w = width or DEFAULT_IMAGE_EDGE
    edge_h = height or DEFAULT_IMAGE_EDGE
    tiles_w = max(1, (edge_w + TILE_SIZE_PX - 1) // TILE_SIZE_PX)
    tiles_h = max(1, (edge_h + TILE_SIZE_PX - 1) // TILE_SIZE_PX)
    return HIGH_DETAIL_BASE_TOKENS + (tiles_w * tiles_h * HIGH_DETAIL_TILE_TOKENS) + prompt_tokens


def estimate_vision_cost_usd(model: str, prompt_tokens: int, completion_tokens: int) -> Decimal:
    """Price a vision call with the Module 1 token catalog."""
    usage = TokenUsage(prompt_tokens=prompt_tokens, completion_tokens=completion_tokens)
    try:
        return estimate_cost_usd(model, usage)
    except KeyError:
        # Unknown live vision models reuse the economy catalog rates.
        return estimate_cost_usd("mock-economy", usage)


def completion_tokens_for_text(text: str) -> int:
    """Estimate completion tokens from extracted character length."""
    if not text:
        return 0
    return max(1, (len(text) + VISION_OUTPUT_TOKENS_PER_CHAR - 1) // VISION_OUTPUT_TOKENS_PER_CHAR)


def zero_cost() -> Decimal:
    """Return a zero USD amount used when native PDF text avoids a vision call."""
    return Decimal("0")
