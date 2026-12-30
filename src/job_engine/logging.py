"""Structured logging setup."""

from __future__ import annotations

import logging
import sys
from typing import Any

import structlog


class _CurrentStderrLogger:
    """Write to the current process stderr so pytest capture cannot stale the stream."""

    def msg(self, message: str) -> None:
        sys.stderr.write(f"{message}\n")
        sys.stderr.flush()

    log = debug = info = warning = error = critical = exception = msg


def _stderr_logger_factory(*_args: Any) -> _CurrentStderrLogger:
    return _CurrentStderrLogger()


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
            structlog.processors.JSONRenderer(),
        ],
        wrapper_class=structlog.make_filtering_bound_logger(numeric_level),
        logger_factory=_stderr_logger_factory,
        cache_logger_on_first_use=False,
    )


def get_logger(name: str) -> structlog.stdlib.BoundLogger:
    """Return a named structured logger."""
    return structlog.get_logger(name)  # type: ignore[no-any-return]
