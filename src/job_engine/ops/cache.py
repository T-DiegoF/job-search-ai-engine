"""Deterministic exact-match response cache with TTL and USD savings tracking."""

from __future__ import annotations

import hashlib
import json
import time
from decimal import Decimal

from job_engine.llm.models import LLMRequest, LLMResponse, TokenUsage
from job_engine.llm.pricing import quantize_usd
from job_engine.ops.models import CachedResponse, CacheStats

DEFAULT_TTL_SECONDS = 3600.0


def cache_key_for_request(request: LLMRequest) -> str:
    """Return a stable SHA-256 key for an exact completion request."""
    payload = {
        "model": request.model,
        "task_name": request.task_name,
        "is_batch": request.is_batch,
        "enable_prompt_cache": request.enable_prompt_cache,
        "sampling": request.sampling.model_dump(mode="json"),
        "messages": [message.model_dump(mode="json") for message in request.messages],
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


class ResponseCache:
    """In-memory exact cache. Repeated identical calls return with $0.00 spend."""

    def __init__(self, *, ttl_seconds: float = DEFAULT_TTL_SECONDS) -> None:
        if ttl_seconds <= 0:
            raise ValueError("ttl_seconds must be positive")
        self._ttl_seconds = ttl_seconds
        self._entries: dict[str, CachedResponse] = {}
        self._hits = 0
        self._misses = 0
        self._savings = Decimal("0")

    @property
    def ttl_seconds(self) -> float:
        return self._ttl_seconds

    def lookup(self, request: LLMRequest, *, now: float | None = None) -> CachedResponse | None:
        """Return a live cache entry or record a miss."""
        key = cache_key_for_request(request)
        entry = self._entries.get(key)
        clock = time.time() if now is None else now
        if entry is None or clock - entry.stored_at_unix > entry.ttl_seconds:
            if entry is not None:
                del self._entries[key]
            self._misses += 1
            return None
        self._hits += 1
        self._savings = quantize_usd(self._savings + entry.original_cost_usd)
        return entry

    def store(
        self,
        request: LLMRequest,
        response: LLMResponse,
        *,
        now: float | None = None,
    ) -> CachedResponse:
        """Insert or replace the exact response for this request."""
        key = cache_key_for_request(request)
        entry = CachedResponse(
            key=key,
            model=response.model,
            content=response.content,
            prompt_tokens=response.usage.prompt_tokens,
            completion_tokens=response.usage.completion_tokens,
            original_cost_usd=response.estimated_cost_usd,
            stored_at_unix=time.time() if now is None else now,
            ttl_seconds=self._ttl_seconds,
        )
        self._entries[key] = entry
        return entry

    def response_from_entry(self, request: LLMRequest, entry: CachedResponse) -> LLMResponse:
        """Rebuild a zero-cost LLMResponse from a cache hit."""
        return LLMResponse(
            request_id=request.request_id or entry.key[:16],
            provider="cache",
            model=entry.model,
            content=entry.content,
            usage=TokenUsage(
                prompt_tokens=entry.prompt_tokens,
                completion_tokens=entry.completion_tokens,
                cached_tokens=entry.prompt_tokens,
            ),
            finish_reason="stop",
            latency_ms=0.0,
            estimated_cost_usd=Decimal("0"),
        )

    def stats(self) -> CacheStats:
        total = self._hits + self._misses
        hit_rate = (self._hits / total) if total else 0.0
        return CacheStats(
            hits=self._hits,
            misses=self._misses,
            savings_usd=self._savings,
            hit_rate=hit_rate,
        )

    def clear(self) -> None:
        self._entries.clear()
        self._hits = 0
        self._misses = 0
        self._savings = Decimal("0")
