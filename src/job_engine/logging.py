"""Structured logging setup."""

from __future__ import annotations

import logging
import sys
from collections.abc import MutableMapping
from typing import Any

import structlog

from job_engine.security.pii import redact_pii

_OPERATIONAL_LOG_KEYS = frozenset(
    {
        "request_id",
        "cost_usd",
        "timestamp",
        "level",
        "event",
        "model",
        "task_name",
        "status",
        "latency_ms",
        "job_posting_id",
        "prompt_version",
        "attempt",
    }
)


class _CurrentStderrLogger:
    """Write to the current process stderr so pytest capture cannot stale the stream."""

    def msg(self, message: str) -> None:
        sys.stderr.write(f"{message}\n")
        sys.stderr.flush()

    log = debug = info = warning = error = critical = exception = msg


def _stderr_logger_factory(*_args: Any) -> _CurrentStderrLogger:
    return _CurrentStderrLogger()


def _redact_event_dict(
    _logger: Any,
    _method: str,
    event_dict: MutableMapping[str, Any],
) -> MutableMapping[str, Any]:
    """Redact PII and secrets from structured log fields before they are emitted."""
    for key, value in list(event_dict.items()):
        if key in _OPERATIONAL_LOG_KEYS:
            continue
        if isinstance(value, str):
            event_dict[key] = redact_pii(value)
    return event_dict


def configure_logging(level: str = "INFO") -> None:
    """Configure structlog + stdlib logging for CLI and API processes."""
    numeric_level = getattr(logging, level.upper(), logging.INFO)
    logging.basicConfig(format="%(message)s", stream=sys.stderr, level=numeric_level)
    structlog.configure(
        processors=[
            structlog.contextvars.merge_contextvars,
            structlog.processors.add_log_level,
            structlog.processors.TimeStamper(fmt="iso", utc=True),
            structlog.processors.StackInfoRenderer(),
            structlog.processors.format_exc_info,
            _redact_event_dict,
            structlog.processors.JSONRenderer(),
        ],
        wrapper_class=structlog.make_filtering_bound_logger(numeric_level),
        logger_factory=_stderr_logger_factory,
        cache_logger_on_first_use=False,
    )


def get_logger(name: str) -> structlog.stdlib.BoundLogger:
    """Return a named structured logger."""
    return structlog.get_logger(name)  # type: ignore[no-any-return]
