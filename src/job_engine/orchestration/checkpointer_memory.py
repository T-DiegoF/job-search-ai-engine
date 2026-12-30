"""In-memory checkpointer used by offline CI and fixture API runs."""

from __future__ import annotations

from job_engine.domain.text import utcnow
from job_engine.orchestration.models import DailyWorkflowState, StepCheckpoint


class InMemoryCheckpointer:
    """Process-local durable store with the same keys as Postgres."""

    def __init__(self) -> None:
        self._states: dict[str, DailyWorkflowState] = {}
        self._checkpoints: dict[tuple[str, str], StepCheckpoint] = {}

    async def save_state(self, state: DailyWorkflowState) -> DailyWorkflowState:
        stored = state.model_copy(update={"updated_at": utcnow()})
        self._states[stored.run_id] = stored
        return stored

    async def load_state(self, run_id: str) -> DailyWorkflowState | None:
        stored = self._states.get(run_id)
        if stored is None:
            return None
        return stored.model_copy(deep=True)

    async def save_checkpoint(self, checkpoint: StepCheckpoint) -> StepCheckpoint:
        stored = checkpoint.model_copy(update={"updated_at": utcnow()})
        self._checkpoints[(stored.run_id, stored.step_key)] = stored
        return stored

    async def load_checkpoint(self, run_id: str, step_key: str) -> StepCheckpoint | None:
        stored = self._checkpoints.get((run_id, step_key))
        if stored is None:
            return None
        return stored.model_copy(deep=True)

    async def list_checkpoints(self, run_id: str) -> list[StepCheckpoint]:
        rows = [
            checkpoint.model_copy(deep=True)
            for (stored_run, _), checkpoint in self._checkpoints.items()
            if stored_run == run_id
        ]
        rows.sort(key=lambda item: item.step_key)
        return rows

    async def succeeded(self, run_id: str, step_key: str) -> StepCheckpoint | None:
        checkpoint = await self.load_checkpoint(run_id, step_key)
        if checkpoint is None or checkpoint.status != "succeeded":
            return None
        return checkpoint
