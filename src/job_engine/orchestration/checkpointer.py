"""Persistent checkpointer protocol for durable workflow state."""

from __future__ import annotations

from typing import Protocol

from job_engine.orchestration.models import DailyWorkflowState, StepCheckpoint


class Checkpointer(Protocol):
    """Load and store workflow runs plus per-step idempotency records."""

    async def save_state(self, state: DailyWorkflowState) -> DailyWorkflowState:
        """Insert or replace the latest state for `state.run_id`."""

    async def load_state(self, run_id: str) -> DailyWorkflowState | None:
        """Return the latest state for a run, if it exists."""

    async def save_checkpoint(self, checkpoint: StepCheckpoint) -> StepCheckpoint:
        """Insert or replace `(run_id, step_key)`."""

    async def load_checkpoint(self, run_id: str, step_key: str) -> StepCheckpoint | None:
        """Return one checkpoint when present."""

    async def list_checkpoints(self, run_id: str) -> list[StepCheckpoint]:
        """Return every checkpoint for a run, ordered by step key."""

    async def succeeded(self, run_id: str, step_key: str) -> StepCheckpoint | None:
        """Return the checkpoint only when that step already succeeded."""
