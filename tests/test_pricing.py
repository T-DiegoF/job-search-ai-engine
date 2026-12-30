"""Cost calculation for standard, cached, reasoning, and batch usage."""

from __future__ import annotations

from decimal import Decimal

import pytest

from job_engine.llm.models import TokenUsage
from job_engine.llm.pricing import cache_hit_savings_usd, estimate_cost_usd, get_model_pricing


def test_standard_cost_uses_input_and_output_rates() -> None:
    usage = TokenUsage(prompt_tokens=1_000_000, completion_tokens=1_000_000)
    cost = estimate_cost_usd("mock-economy", usage)
    assert cost == Decimal("0.6000000000")


def test_prompt_cache_hit_uses_discounted_cached_rate() -> None:
    usage = TokenUsage(
        prompt_tokens=1_000_000,
        completion_tokens=0,
        cached_tokens=1_000_000,
    )
    cost = estimate_cost_usd("mock-economy", usage)
    assert cost == Decimal("0.0100000000")
    savings = cache_hit_savings_usd("mock-economy", 1_000_000)
    assert savings == Decimal("0.0900000000")


def test_reasoning_tokens_are_billed_separately_from_visible_output() -> None:
    usage = TokenUsage(
        prompt_tokens=0,
        completion_tokens=1_000_000,
        reasoning_tokens=400_000,
    )
    pricing = get_model_pricing("mock-reasoning")
    expected = (
        Decimal("600000") * pricing.output_per_million
        + Decimal("400000") * pricing.reasoning_per_million
    ) / Decimal("1000000")
    assert estimate_cost_usd("mock-reasoning", usage) == expected.quantize(Decimal("0.0000000001"))


def test_batch_discount_halves_standard_cost() -> None:
    usage = TokenUsage(prompt_tokens=1_000_000, completion_tokens=1_000_000)
    full = estimate_cost_usd("mock-balanced", usage, is_batch=False)
    discounted = estimate_cost_usd("mock-balanced", usage, is_batch=True)
    assert discounted == (full / 2).quantize(Decimal("0.0000000001"))


def test_unknown_model_raises() -> None:
    with pytest.raises(KeyError, match="Unknown model"):
        get_model_pricing("not-a-real-model")
