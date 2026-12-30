"""Typed production-ops failures for budgets, rate limits, and routing."""

from __future__ import annotations


class OpsError(Exception):
    """Base error for production control-plane failures."""


class BudgetExceededError(OpsError):
    """Raised when a call would exceed the daily USD budget."""


class RateLimitExceededError(OpsError):
    """Raised when the token-bucket limiter has no remaining capacity."""


class ModelRetiredError(OpsError):
    """Raised when a retired model has no usable migration target."""


class RoutingError(OpsError):
    """Raised when no provider in the fallback chain can serve a request."""
