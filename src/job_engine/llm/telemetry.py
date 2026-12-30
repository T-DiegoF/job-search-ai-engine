"""Aggregation helpers for telemetry summaries (error rate, p50/p95, cache savings)."""

from __future__ import annotations

from collections import defaultdict
from decimal import Decimal
from math import ceil

from job_engine.llm.models import (
    LLMCallRecord,
    TelemetryGroupSummary,
    TelemetrySummary,
)
from job_engine.llm.pricing import cache_hit_savings_usd, quantize_usd


def percentile(values: list[float], pct: float) -> float:
    """Nearest-rank percentile. Empty input returns 0.0."""
    if not values:
        return 0.0
    if pct <= 0:
        return min(values)
    if pct >= 100:
        return max(values)
    ordered = sorted(values)
    rank = max(1, ceil((pct / 100) * len(ordered)))
    return ordered[rank - 1]


def summarize_calls(calls: list[LLMCallRecord]) -> TelemetrySummary:
    """Build ledger-wide metrics plus breakdowns by model and task name."""
    total_cost = sum((call.estimated_cost_usd for call in calls), Decimal("0"))
    error_count = sum(1 for call in calls if call.status == "error")
    total = len(calls)
    return TelemetrySummary(
        total_calls=total,
        error_rate=(error_count / total) if total else 0.0,
        total_cost_usd=quantize_usd(total_cost),
        by_model=_group(calls, key="model"),
        by_task_name=_group(calls, key="task_name"),
    )


def _group(calls: list[LLMCallRecord], *, key: str) -> list[TelemetryGroupSummary]:
    buckets: dict[str, list[LLMCallRecord]] = defaultdict(list)
    for call in calls:
        buckets[getattr(call, key)].append(call)
    summaries = [_summarize_group(name, rows) for name, rows in buckets.items()]
    summaries.sort(key=lambda item: item.key)
    return summaries


def _summarize_group(name: str, rows: list[LLMCallRecord]) -> TelemetryGroupSummary:
    count = len(rows)
    errors = sum(1 for row in rows if row.status == "error")
    prompt = sum(row.prompt_tokens for row in rows)
    completion = sum(row.completion_tokens for row in rows)
    cached = sum(row.cached_tokens for row in rows)
    reasoning = sum(row.reasoning_tokens for row in rows)
    total_cost = sum((row.estimated_cost_usd for row in rows), Decimal("0"))
    savings = Decimal("0")
    for row in rows:
        if row.status == "success":
            savings += cache_hit_savings_usd(row.model, row.cached_tokens, is_batch=row.is_batch)
    latencies = [row.latency_ms for row in rows]
    ttfts = [row.ttft_ms for row in rows if row.ttft_ms is not None]
    avg_ttft = (sum(ttfts) / len(ttfts)) if ttfts else None
    return TelemetryGroupSummary(
        key=name,
        call_count=count,
        error_count=errors,
        error_rate=(errors / count) if count else 0.0,
        total_prompt_tokens=prompt,
        total_completion_tokens=completion,
        total_cached_tokens=cached,
        total_reasoning_tokens=reasoning,
        avg_prompt_tokens=(prompt / count) if count else 0.0,
        avg_completion_tokens=(completion / count) if count else 0.0,
        total_cost_usd=quantize_usd(total_cost),
        avg_cost_usd=quantize_usd(total_cost / count) if count else Decimal("0"),
        cache_hit_savings_usd=quantize_usd(savings),
        p50_latency_ms=percentile(latencies, 50),
        p95_latency_ms=percentile(latencies, 95),
        avg_ttft_ms=avg_ttft,
    )
