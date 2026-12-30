"""Build alert stores and production runtimes."""

from __future__ import annotations

import asyncpg

from job_engine.ops.runtime import OpsRuntime, set_ops_runtime
from job_engine.ops.store import AlertRepository
from job_engine.ops.store_memory import InMemoryAlertRepository
from job_engine.ops.store_postgres import PostgresAlertRepository


def build_alert_repository(pool: asyncpg.Pool | None = None) -> AlertRepository:
    """Return a Postgres alert store when a pool is available, else memory."""
    if pool is None:
        return InMemoryAlertRepository()
    return PostgresAlertRepository(pool)


def build_ops_runtime(
    pool: asyncpg.Pool | None = None,
    *,
    guards_enabled: bool = True,
) -> OpsRuntime:
    """Create and install the process runtime used by the API."""
    runtime = OpsRuntime(
        alert_store=build_alert_repository(pool),
        guards_enabled=guards_enabled,
    )
    return set_ops_runtime(runtime)
