"""In-memory and Postgres task queues for durable node dispatch."""

from __future__ import annotations

import json
from typing import Any, Protocol
from uuid import uuid4

import asyncpg

from job_engine.orchestration.models import QueuedTask, TaskStatus

_UPSERT_TASK_SQL = """
INSERT INTO workflow_tasks (
    task_id, run_id, node, payload, status, attempts, updated_at
) VALUES ($1, $2, $3, $4::jsonb, $5, $6, now())
ON CONFLICT (task_id) DO UPDATE SET
    status = EXCLUDED.status,
    attempts = EXCLUDED.attempts,
    payload = EXCLUDED.payload,
    updated_at = now()
"""


class TaskQueue(Protocol):
    """Async job queue used to dispatch graph nodes."""

    async def enqueue(self, task: QueuedTask) -> QueuedTask:
        """Add a pending task."""

    async def dequeue(self) -> QueuedTask | None:
        """Claim the next pending task, if any."""

    async def ack(self, task_id: str, *, status: TaskStatus = "succeeded") -> None:
        """Mark a claimed task succeeded or failed."""


def new_task(run_id: str, node: str, payload: dict[str, Any] | None = None) -> QueuedTask:
    """Create a pending queue task for one graph node."""
    return QueuedTask(
        task_id=str(uuid4()),
        run_id=run_id,
        node=node,
        payload=payload or {},
    )


class InMemoryTaskQueue:
    """FIFO process-local queue for offline CI."""

    def __init__(self) -> None:
        self._pending: list[QueuedTask] = []
        self._tasks: dict[str, QueuedTask] = {}

    async def enqueue(self, task: QueuedTask) -> QueuedTask:
        stored = task.model_copy(update={"status": "pending"})
        self._tasks[stored.task_id] = stored
        self._pending.append(stored)
        return stored

    async def dequeue(self) -> QueuedTask | None:
        if not self._pending:
            return None
        task = self._pending.pop(0)
        claimed = task.model_copy(update={"status": "running", "attempts": task.attempts + 1})
        self._tasks[claimed.task_id] = claimed
        return claimed

    async def ack(self, task_id: str, *, status: TaskStatus = "succeeded") -> None:
        current = self._tasks.get(task_id)
        if current is None:
            return
        self._tasks[task_id] = current.model_copy(update={"status": status})

    def pending_count(self) -> int:
        """Return the number of tasks still waiting to run."""
        return len(self._pending)


class PostgresTaskQueue:
    """Postgres-backed queue stored in `workflow_tasks`."""

    def __init__(self, pool: asyncpg.Pool) -> None:
        self._pool = pool

    async def enqueue(self, task: QueuedTask) -> QueuedTask:
        stored = task.model_copy(update={"status": "pending"})
        await self._write(stored)
        return stored

    async def dequeue(self) -> QueuedTask | None:
        async with self._pool.acquire() as connection, connection.transaction():
            row = await connection.fetchrow(
                """
                SELECT task_id, run_id, node, payload, status, attempts
                FROM workflow_tasks
                WHERE status = 'pending'
                ORDER BY created_at
                FOR UPDATE SKIP LOCKED
                LIMIT 1
                """
            )
            if row is None:
                return None
            claimed = _row_to_task(row).model_copy(
                update={"status": "running", "attempts": int(row["attempts"]) + 1}
            )
            await connection.execute(
                """
                UPDATE workflow_tasks
                SET status = 'running', attempts = $2, updated_at = now()
                WHERE task_id = $1
                """,
                claimed.task_id,
                claimed.attempts,
            )
            return claimed

    async def ack(self, task_id: str, *, status: TaskStatus = "succeeded") -> None:
        async with self._pool.acquire() as connection:
            await connection.execute(
                """
                UPDATE workflow_tasks
                SET status = $2, updated_at = now()
                WHERE task_id = $1
                """,
                task_id,
                status,
            )

    async def _write(self, task: QueuedTask) -> None:
        async with self._pool.acquire() as connection:
            await connection.execute(
                _UPSERT_TASK_SQL,
                task.task_id,
                task.run_id,
                task.node,
                json.dumps(task.payload),
                task.status,
                task.attempts,
            )


def _row_to_task(row: asyncpg.Record) -> QueuedTask:
    payload = row["payload"]
    if isinstance(payload, str):
        payload = json.loads(payload)
    if not isinstance(payload, dict):
        payload = {}
    return QueuedTask(
        task_id=row["task_id"],
        run_id=row["run_id"],
        node=row["node"],
        payload=payload,
        status=row["status"],
        attempts=int(row["attempts"]),
    )
