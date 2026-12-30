"""JSON file checkpointer so CLI dry-runs can resume across processes."""

from __future__ import annotations

import json
from pathlib import Path

from job_engine.domain.text import utcnow
from job_engine.orchestration.models import DailyWorkflowState, StepCheckpoint


class FileCheckpointer:
    """Filesystem checkpointer with the same `(run_id, step_key)` keys."""

    def __init__(self, root: Path) -> None:
        self._root = root
        self._root.mkdir(parents=True, exist_ok=True)

    def _run_dir(self, run_id: str) -> Path:
        path = self._root / run_id
        path.mkdir(parents=True, exist_ok=True)
        return path

    def _state_path(self, run_id: str) -> Path:
        return self._run_dir(run_id) / "state.json"

    def _checkpoint_path(self, run_id: str, step_key: str) -> Path:
        safe = step_key.replace("/", "_")
        return self._run_dir(run_id) / f"{safe}.checkpoint.json"

    async def save_state(self, state: DailyWorkflowState) -> DailyWorkflowState:
        stored = state.model_copy(update={"updated_at": utcnow()})
        self._state_path(stored.run_id).write_text(
            stored.model_dump_json(),
            encoding="utf-8",
        )
        return stored

    async def load_state(self, run_id: str) -> DailyWorkflowState | None:
        path = self._root / run_id / "state.json"
        if not path.is_file():
            return None
        return DailyWorkflowState.model_validate_json(path.read_text(encoding="utf-8"))

    async def save_checkpoint(self, checkpoint: StepCheckpoint) -> StepCheckpoint:
        stored = checkpoint.model_copy(update={"updated_at": utcnow()})
        self._checkpoint_path(stored.run_id, stored.step_key).write_text(
            stored.model_dump_json(),
            encoding="utf-8",
        )
        return stored

    async def load_checkpoint(self, run_id: str, step_key: str) -> StepCheckpoint | None:
        path = self._root / run_id / f"{step_key.replace('/', '_')}.checkpoint.json"
        if not path.is_file():
            return None
        return StepCheckpoint.model_validate_json(path.read_text(encoding="utf-8"))

    async def list_checkpoints(self, run_id: str) -> list[StepCheckpoint]:
        run_dir = self._root / run_id
        if not run_dir.is_dir():
            return []
        rows: list[StepCheckpoint] = []
        for path in sorted(run_dir.glob("*.checkpoint.json")):
            rows.append(StepCheckpoint.model_validate_json(path.read_text(encoding="utf-8")))
        rows.sort(key=lambda item: item.step_key)
        return rows

    async def succeeded(self, run_id: str, step_key: str) -> StepCheckpoint | None:
        checkpoint = await self.load_checkpoint(run_id, step_key)
        if checkpoint is None or checkpoint.status != "succeeded":
            return None
        return checkpoint

    def dump_json(self, run_id: str) -> dict[str, object]:
        """Return a debug snapshot used by CLI persistence helpers."""
        state_path = self._root / run_id / "state.json"
        if not state_path.is_file():
            return {}
        payload = json.loads(state_path.read_text(encoding="utf-8"))
        if isinstance(payload, dict):
            return payload
        return {}
