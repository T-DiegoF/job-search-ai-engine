"""Postgres checkpointer keyed by run_id and `(run_id, step_key)`."""

from __future__ import annotations

import json
from typing import Any

import asyncpg

from job_engine.orchestration.models import DailyWorkflowState, StepCheckpoint

_UPSERT_RUN_SQL = """
INSERT INTO workflow_runs (run_id, status, current_node, state, updated_at)
VALUES ($1, $2, $3, $4::jsonb, now())
ON CONFLICT (run_id) DO UPDATE SET
    status = EXCLUDED.status,
    current_node = EXCLUDED.current_node,
    state = EXCLUDED.state,
    updated_at = now()
"""

_UPSERT_STEP_SQL = """
INSERT INTO workflow_step_checkpoints (
    run_id, step_key, status, output, attempts, cost_usd, error, updated_at
) VALUES ($1, $2, $3, $4::jsonb, $5, $6, $7, now())
ON CONFLICT (run_id, step_key) DO UPDATE SET
    status = EXCLUDED.status,
    output = EXCLUDED.output,
    attempts = EXCLUDED.attempts,
    cost_usd = EXCLUDED.cost_usd,
    error = EXCLUDED.error,
    updated_at = now()
"""


def _as_dict(payload: Any) -> dict[str, Any]:
    if isinstance(payload, str):
        loaded = json.loads(payload)
        if isinstance(loaded, dict):
            return loaded
        raise ValueError("checkpoint payload must be a JSON object")
    if isinstance(payload, dict):
        return payload
    raise ValueError("checkpoint payload must be a JSON object")


class PostgresCheckpointer:
    """Postgres-backed workflow runs and per-step checkpoints."""

    def __init__(self, pool: asyncpg.Pool) -> None:
        self._pool = pool

    async def save_state(self, state: DailyWorkflowState) -> DailyWorkflowState:
        payload = state.model_dump(mode="json")
        async with self._pool.acquire() as connection:
            await connection.execute(
                _UPSERT_RUN_SQL,
                state.run_id,
                state.status,
                state.current_node,
                json.dumps(payload),
            )
        loaded = await self.load_state(state.run_id)
        return loaded or state

    async def load_state(self, run_id: str) -> DailyWorkflowState | None:
        async with self._pool.acquire() as connection:
            row = await connection.fetchrow(
                "SELECT state FROM workflow_runs WHERE run_id = $1",
                run_id,
            )
        if row is None:
            return None
        return DailyWorkflowState.model_validate(_as_dict(row["state"]))

    async def save_checkpoint(self, checkpoint: StepCheckpoint) -> StepCheckpoint:
        async with self._pool.acquire() as connection:
            await connection.execute(
                _UPSERT_STEP_SQL,
                checkpoint.run_id,
                checkpoint.step_key,
                checkpoint.status,
                json.dumps(checkpoint.output),
                checkpoint.attempts,
                checkpoint.cost_usd,
                checkpoint.error,
            )
        loaded = await self.load_checkpoint(checkpoint.run_id, checkpoint.step_key)
        return loaded or checkpoint

    async def load_checkpoint(self, run_id: str, step_key: str) -> StepCheckpoint | None:
        async with self._pool.acquire() as connection:
            row = await connection.fetchrow(
                """
                SELECT run_id, step_key, status, output, attempts, cost_usd, error, updated_at
                FROM workflow_step_checkpoints
                WHERE run_id = $1 AND step_key = $2
                """,
                run_id,
                step_key,
            )
        if row is None:
            return None
        return _row_to_checkpoint(row)

    async def list_checkpoints(self, run_id: str) -> list[StepCheckpoint]:
        async with self._pool.acquire() as connection:
            rows = await connection.fetch(
                """
                SELECT run_id, step_key, status, output, attempts, cost_usd, error, updated_at
                FROM workflow_step_checkpoints
                WHERE run_id = $1
                ORDER BY step_key
                """,
                run_id,
            )
        return [_row_to_checkpoint(row) for row in rows]

    async def succeeded(self, run_id: str, step_key: str) -> StepCheckpoint | None:
        checkpoint = await self.load_checkpoint(run_id, step_key)
        if checkpoint is None or checkpoint.status != "succeeded":
            return None
        return checkpoint


def _row_to_checkpoint(row: asyncpg.Record) -> StepCheckpoint:
    return StepCheckpoint(
        run_id=row["run_id"],
        step_key=row["step_key"],
        status=row["status"],
        output=_as_dict(row["output"]),
        attempts=int(row["attempts"]),
        cost_usd=row["cost_usd"],
        error=row["error"],
        updated_at=row["updated_at"],
    )
