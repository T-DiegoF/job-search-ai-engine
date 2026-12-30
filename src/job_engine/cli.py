"""CLI entrypoint for fixture dry-runs, live ingestion, and the API server."""

from __future__ import annotations

import argparse
import asyncio
import json
from typing import Any

from job_engine.config import get_settings
from job_engine.db.memory import InMemoryJobRepository
from job_engine.db.migrate import apply_migrations
from job_engine.db.postgres import PostgresJobRepository, create_pool
from job_engine.db.repository import JobListFilters, JobRepository
from job_engine.filters.engine import HardFilterEngine, default_profile
from job_engine.ingest.factory import build_connectors
from job_engine.ingest.pipeline import IngestPipeline
from job_engine.logging import configure_logging, get_logger

logger = get_logger(__name__)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="job-engine",
        description="Job Search AI Engine — Module 0 CLI",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    ingest = sub.add_parser("ingest", help="Run the multi-source ingestion pipeline")
    ingest.add_argument(
        "--mode",
        choices=("fixture", "live"),
        default="fixture",
        help="fixture reads local payloads; live calls public job-board APIs",
    )
    ingest.add_argument(
        "--dry-run",
        action="store_true",
        help="Use an in-memory repository even if DATABASE_URL is set",
    )
    ingest.add_argument(
        "--apply-filters",
        action="store_true",
        help="Evaluate deterministic hard filters after ingestion",
    )
    ingest.add_argument(
        "--twice",
        action="store_true",
        help="Run ingestion twice to demonstrate idempotency",
    )

    sub.add_parser("serve", help="Start the FastAPI service")
    return parser


async def _repository_from_settings(dry_run: bool) -> tuple[JobRepository, Any]:
    settings = get_settings()
    if dry_run or not settings.database_url:
        return InMemoryJobRepository(), None
    pool = await create_pool(settings.database_url)
    await apply_migrations(pool)
    return PostgresJobRepository(pool), pool


async def run_ingest(args: argparse.Namespace) -> int:
    settings = get_settings()
    configure_logging(settings.log_level)
    repository, pool = await _repository_from_settings(args.dry_run)
    connectors, client = build_connectors(settings, mode=args.mode)
    try:
        pipeline = IngestPipeline(connectors, repository)
        first = await pipeline.run()
        payload: dict[str, Any] = {"run_1": first.model_dump(mode="json")}
        if args.twice:
            second = await pipeline.run()
            payload["run_2"] = second.model_dump(mode="json")
            payload["idempotent"] = second.inserted == 0
        if args.apply_filters:
            engine = HardFilterEngine(default_profile(settings))
            jobs = await repository.list_jobs(JobListFilters(limit=500))
            evaluated = [
                {
                    "source": job.source,
                    "external_id": job.external_id,
                    "title": job.title,
                    "result": engine.evaluate(job).model_dump(),
                }
                for job in jobs
            ]
            payload["filters"] = evaluated
        print(json.dumps(payload, indent=2, default=str))
        return 0 if not first.errors else 1
    finally:
        if client is not None:
            await client.aclose()
        if pool is not None:
            await pool.close()


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "serve":
        from job_engine.api.app import run

        run()
        return
    raise SystemExit(asyncio.run(run_ingest(args)))


if __name__ == "__main__":
    main()
