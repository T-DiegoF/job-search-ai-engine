"""Token-bucket rate limiting and a hard daily USD budget cap."""

from __future__ import annotations

import time
from collections.abc import Callable
from datetime import UTC, datetime
from decimal import Decimal

from job_engine.llm.pricing import quantize_usd
from job_engine.ops.errors import BudgetExceededError, RateLimitExceededError

Clock = Callable[[], float]
DayStamp = Callable[[], str]

DEFAULT_BUCKET_CAPACITY = 500.0
DEFAULT_REFILL_PER_SECOND = 50.0
DEFAULT_DAILY_BUDGET_USD = Decimal("5.00")
BUDGET_ALERT_RATIO = 0.80


def utc_day_stamp() -> str:
    """Return the current UTC calendar day."""
    return datetime.now(UTC).strftime("%Y-%m-%d")


class UsageLimiter:
    """Admit LLM calls only while rate-limit tokens and daily budget remain."""

    def __init__(
        self,
        *,
        capacity: float = DEFAULT_BUCKET_CAPACITY,
        refill_per_second: float = DEFAULT_REFILL_PER_SECOND,
        daily_budget_usd: Decimal = DEFAULT_DAILY_BUDGET_USD,
        clock: Clock | None = None,
        day_stamp: DayStamp | None = None,
    ) -> None:
        if capacity <= 0 or refill_per_second <= 0:
            raise ValueError("capacity and refill_per_second must be positive")
        if daily_budget_usd <= 0:
            raise ValueError("daily_budget_usd must be positive")
        self._capacity = capacity
        self._refill_per_second = refill_per_second
        self._daily_budget = daily_budget_usd
        self._clock = clock or time.monotonic
        self._day_stamp = day_stamp or utc_day_stamp
        self._tokens = capacity
        self._updated_at = self._clock()
        self._day = self._day_stamp()
        self._spend = Decimal("0")
        self.blocked_calls = 0

    @property
    def daily_budget_usd(self) -> Decimal:
        return self._daily_budget

    @property
    def daily_spend_usd(self) -> Decimal:
        self._roll_day()
        return self._spend

    def budget_ratio(self) -> float:
        self._roll_day()
        if self._daily_budget == 0:
            return 1.0
        return float(self._spend / self._daily_budget)

    def acquire(self, *, estimated_cost_usd: Decimal, essential: bool = True) -> None:
        """Consume one rate-limit token and reserve budget for the upcoming call."""
        self._refill()
        self._roll_day()
        if self._tokens < 1.0:
            self.blocked_calls += 1
            raise RateLimitExceededError("LLM rate limit exceeded")
        projected = self._spend + estimated_cost_usd
        if projected > self._daily_budget:
            self.blocked_calls += 1
            kind = "essential" if essential else "non-essential"
            raise BudgetExceededError(
                f"Daily budget {self._daily_budget} USD would be exceeded by a {kind} call"
            )
        if (not essential) and self.budget_ratio() >= BUDGET_ALERT_RATIO:
            self.blocked_calls += 1
            raise BudgetExceededError(
                "Daily budget is above 80%; non-essential LLM calls are hard-stopped"
            )
        self._tokens -= 1.0

    def record_spend(self, cost_usd: Decimal) -> None:
        """Add realized spend after a successful provider call."""
        self._roll_day()
        self._spend = quantize_usd(self._spend + cost_usd)

    def _refill(self) -> None:
        now = self._clock()
        elapsed = max(0.0, now - self._updated_at)
        self._tokens = min(self._capacity, self._tokens + elapsed * self._refill_per_second)
        self._updated_at = now

    def _roll_day(self) -> None:
        current = self._day_stamp()
        if current != self._day:
            self._day = current
            self._spend = Decimal("0")
