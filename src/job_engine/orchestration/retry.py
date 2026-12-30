"""Bounded exponential backoff for transient workflow step failures."""

from __future__ import annotations

from collections.abc import Awaitable, Callable

from job_engine.llm.errors import LLMError
from job_engine.llm.retry import Sleeper, default_sleeper
from job_engine.orchestration.errors import SimulatedCrash, TransientStepError

RETRYABLE_EXCEPTIONS: tuple[type[BaseException], ...] = (
    TransientStepError,
    TimeoutError,
    ConnectionError,
)


def is_retryable(exc: BaseException) -> bool:
    """Return True when a step failure is safe to retry."""
    if isinstance(exc, SimulatedCrash):
        return False
    if isinstance(exc, LLMError):
        return exc.retryable
    return isinstance(exc, RETRYABLE_EXCEPTIONS)


class StepRetryPolicy:
    """Retry transient step errors with bounded exponential backoff."""

    def __init__(
        self,
        *,
        max_attempts: int = 3,
        base_delay_seconds: float = 0.05,
        max_delay_seconds: float = 1.0,
        sleeper: Sleeper | None = None,
    ) -> None:
        if max_attempts < 1:
            raise ValueError("max_attempts must be at least 1")
        self.max_attempts = max_attempts
        self.base_delay_seconds = base_delay_seconds
        self.max_delay_seconds = max_delay_seconds
        self._sleeper = sleeper or default_sleeper

    def delay_for_attempt(self, attempt: int) -> float:
        """Return the backoff delay after a failed attempt number."""
        raw = self.base_delay_seconds * (2 ** (attempt - 1))
        return min(self.max_delay_seconds, raw)

    async def run[T](
        self,
        operation: Callable[[], Awaitable[T]],
        *,
        on_attempt: Callable[[int], Awaitable[None]] | None = None,
    ) -> T:
        """Execute `operation`, retrying only transient failures."""
        attempt = 1
        while True:
            if on_attempt is not None:
                await on_attempt(attempt)
            try:
                return await operation()
            except Exception as exc:
                if not is_retryable(exc) or attempt >= self.max_attempts:
                    raise
                await self._sleeper(self.delay_for_attempt(attempt))
                attempt += 1
