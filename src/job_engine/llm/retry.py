"""Bounded exponential backoff for retryable LLM failures."""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable

from job_engine.llm.errors import LLMError

Sleeper = Callable[[float], Awaitable[None]]


async def default_sleeper(delay_seconds: float) -> None:
    """Sleep using the running event loop."""
    await asyncio.sleep(delay_seconds)


async def retry_async[T](
    operation: Callable[[], Awaitable[T]],
    *,
    max_attempts: int = 3,
    base_delay_seconds: float = 0.05,
    max_delay_seconds: float = 1.0,
    sleeper: Sleeper | None = None,
) -> T:
    """Retry retryable LLMError failures with bounded exponential backoff."""
    if max_attempts < 1:
        raise ValueError("max_attempts must be at least 1")
    sleep = sleeper or default_sleeper
    attempt = 1
    while True:
        try:
            return await operation()
        except LLMError as exc:
            if not exc.retryable or attempt >= max_attempts:
                raise
            delay = min(max_delay_seconds, base_delay_seconds * (2 ** (attempt - 1)))
            await sleep(delay)
            attempt += 1
