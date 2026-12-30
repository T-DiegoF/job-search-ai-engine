"""Orchestration errors for crashes, missing runs, and exhausted retries."""

from __future__ import annotations


class OrchestrationError(Exception):
    """Base error for durable workflow execution."""


class WorkflowNotFoundError(OrchestrationError):
    """Raised when a run_id is unknown to the checkpointer."""


class SimulatedCrash(OrchestrationError):
    """Deterministic process cut used to prove crash/resume idempotency."""

    def __init__(self, message: str) -> None:
        super().__init__(message)
        self.message = message


class TransientStepError(OrchestrationError):
    """Retryable step failure such as a temporary provider or network blip."""


class StepRetryExhaustedError(OrchestrationError):
    """Raised when a step still fails after the bounded retry budget."""


class WorkflowConflictError(OrchestrationError):
    """Raised when a run cannot accept the requested transition."""
