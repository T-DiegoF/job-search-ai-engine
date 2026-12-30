"""Versioned model pricing catalog and pure cost calculation helpers."""

from __future__ import annotations

from decimal import ROUND_HALF_UP, Decimal
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from job_engine.llm.models import TokenUsage

PRICING_CATALOG_VERSION = "2026-12-15"
TOKENS_PER_MILLION = Decimal("1000000")
COST_QUANTUM = Decimal("0.0000000001")
ModelTier = Literal["economy", "balanced", "reasoning"]


class ModelPricing(BaseModel):
    """Per-million-token list prices and context limits for one model."""

    model_config = ConfigDict(extra="forbid")

    model: str
    provider: str
    tier: ModelTier
    context_window: int = Field(gt=0)
    input_per_million: Decimal
    output_per_million: Decimal
    cached_input_per_million: Decimal
    cache_write_per_million: Decimal
    reasoning_per_million: Decimal
    batch_discount: Decimal = Field(ge=0, le=1)
    is_reasoning_model: bool = False


def _price(
    model: str,
    provider: str,
    tier: ModelTier,
    context_window: int,
    input_rate: str,
    output_rate: str,
    cached_rate: str,
    cache_write_rate: str,
    *,
    reasoning_rate: str | None = None,
    batch_discount: str = "0.50",
    is_reasoning_model: bool = False,
) -> ModelPricing:
    return ModelPricing(
        model=model,
        provider=provider,
        tier=tier,
        context_window=context_window,
        input_per_million=Decimal(input_rate),
        output_per_million=Decimal(output_rate),
        cached_input_per_million=Decimal(cached_rate),
        cache_write_per_million=Decimal(cache_write_rate),
        reasoning_per_million=Decimal(reasoning_rate or output_rate),
        batch_discount=Decimal(batch_discount),
        is_reasoning_model=is_reasoning_model,
    )


# Standard short-context list prices as of PRICING_CATALOG_VERSION.
# Mock models reuse the same rates so offline benchmarks stay comparable.
PRICING_CATALOG: dict[str, ModelPricing] = {
    "gpt-6-luna": _price(
        "gpt-6-luna", "openai", "economy", 272_000, "0.10", "0.50", "0.01", "0.125"
    ),
    "gpt-6.1-terra": _price(
        "gpt-6.1-terra", "openai", "balanced", 272_000, "1.00", "5.00", "0.05", "1.25"
    ),
    "gpt-6.3-astra": _price(
        "gpt-6.3-astra",
        "openai",
        "reasoning",
        272_000,
        "8.00",
        "40.00",
        "0.40",
        "10.00",
        is_reasoning_model=True,
    ),
    "claude-haiku-5-5": _price(
        "claude-haiku-5-5", "anthropic", "economy", 200_000, "0.10", "0.50", "0.01", "0.125"
    ),
    "claude-sonnet-5-6": _price(
        "claude-sonnet-5-6", "anthropic", "balanced", 200_000, "2.00", "10.00", "0.10", "2.50"
    ),
    "claude-opus-5-6": _price(
        "claude-opus-5-6",
        "anthropic",
        "reasoning",
        200_000,
        "4.00",
        "20.00",
        "0.20",
        "5.00",
        is_reasoning_model=True,
    ),
    "mock-economy": _price(
        "mock-economy", "mock", "economy", 128_000, "0.10", "0.50", "0.01", "0.125"
    ),
    "mock-balanced": _price(
        "mock-balanced", "mock", "balanced", 128_000, "1.00", "5.00", "0.05", "1.25"
    ),
    "mock-reasoning": _price(
        "mock-reasoning",
        "mock",
        "reasoning",
        128_000,
        "8.00",
        "40.00",
        "0.40",
        "10.00",
        is_reasoning_model=True,
    ),
    "mock-tiny": _price("mock-tiny", "mock", "economy", 64, "0.10", "0.50", "0.01", "0.125"),
    "mock-economy-legacy": _price(
        "mock-economy-legacy", "mock", "economy", 128_000, "0.10", "0.50", "0.01", "0.125"
    ),
    "mock-economy-retired": _price(
        "mock-economy-retired", "mock", "economy", 128_000, "0.10", "0.50", "0.01", "0.125"
    ),
    "gpt-4.1-mini": _price(
        "gpt-4.1-mini", "openai", "economy", 128_000, "0.40", "1.60", "0.10", "0.40"
    ),
    "gpt-4o-mini-2024-07-18": _price(
        "gpt-4o-mini-2024-07-18", "openai", "economy", 128_000, "0.15", "0.60", "0.075", "0.15"
    ),
    "llama-3.2-3b": _price(
        "llama-3.2-3b", "local-open-model", "economy", 128_000, "0", "0", "0", "0"
    ),
    "qwen2.5-3b": _price("qwen2.5-3b", "local-open-model", "economy", 128_000, "0", "0", "0", "0"),
    "local-open-model": _price(
        "local-open-model", "local-open-model", "economy", 128_000, "0", "0", "0", "0"
    ),
}

TIER_MODELS: dict[ModelTier, tuple[str, ...]] = {
    "economy": ("mock-economy", "gpt-6-luna", "claude-haiku-5-5"),
    "balanced": ("mock-balanced", "gpt-6.1-terra", "claude-sonnet-5-6"),
    "reasoning": ("mock-reasoning", "gpt-6.3-astra", "claude-opus-5-6"),
}


def get_model_pricing(model: str) -> ModelPricing:
    """Return catalog pricing for a known model, or raise KeyError."""
    try:
        return PRICING_CATALOG[model]
    except KeyError as exc:
        known = ", ".join(sorted(PRICING_CATALOG))
        raise KeyError(f"Unknown model '{model}'. Known models: {known}") from exc


def quantize_usd(value: Decimal) -> Decimal:
    """Round USD amounts to a stable 10-decimal quantum."""
    return value.quantize(COST_QUANTUM, rounding=ROUND_HALF_UP)


def _token_cost(tokens: int, rate_per_million: Decimal) -> Decimal:
    return (Decimal(tokens) * rate_per_million) / TOKENS_PER_MILLION


def estimate_cost_usd(
    model: str,
    usage: TokenUsage,
    *,
    is_batch: bool = False,
) -> Decimal:
    """Compute an exact USD estimate from normalized token usage."""
    pricing = get_model_pricing(model)
    visible_output = max(0, usage.completion_tokens - usage.reasoning_tokens)
    cost = (
        _token_cost(usage.uncached_prompt_tokens, pricing.input_per_million)
        + _token_cost(usage.cached_tokens, pricing.cached_input_per_million)
        + _token_cost(usage.cache_write_tokens, pricing.cache_write_per_million)
        + _token_cost(visible_output, pricing.output_per_million)
        + _token_cost(usage.reasoning_tokens, pricing.reasoning_per_million)
    )
    if is_batch:
        cost *= Decimal("1") - pricing.batch_discount
    return quantize_usd(cost)


def cache_hit_savings_usd(model: str, cached_tokens: int, *, is_batch: bool = False) -> Decimal:
    """Return USD saved by reading cached input tokens instead of fresh input."""
    if cached_tokens <= 0:
        return Decimal("0")
    pricing = get_model_pricing(model)
    savings = _token_cost(
        cached_tokens,
        pricing.input_per_million - pricing.cached_input_per_million,
    )
    if is_batch:
        savings *= Decimal("1") - pricing.batch_discount
    return quantize_usd(savings)


def list_models_for_tier(tier: ModelTier) -> tuple[str, ...]:
    """Return catalog model ids for a capability tier."""
    return TIER_MODELS[tier]
