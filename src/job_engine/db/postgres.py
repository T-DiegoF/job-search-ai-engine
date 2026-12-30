"""Async Postgres repository with ON CONFLICT idempotent upserts."""

from __future__ import annotations

import json
from collections.abc import Sequence
from datetime import datetime
from typing import Any

import asyncpg

from job_engine.db.repository import JobListFilters
from job_engine.domain.job_card import split_job_posting_id
from job_engine.domain.models import (
    EnglishRequirement,
    JobPosting,
    RemotePolicy,
    UpsertResult,
)
from job_engine.domain.text import ensure_utc

_UPSERT_SQL = """
INSERT INTO job_postings (
    source,
    external_id,
    canonical_url,
    company_name,
    title,
    description_raw,
    location,
    remote_policy,
    english_requirement,
    company_size_max,
    salary_raw,
    posted_at,
    ingested_at,
    content_hash,
    raw_metadata
) VALUES (
    $1, $2, $3, $4, $5, $6, $7, $8, $9, $10, $11, $12, $13, $14, $15::jsonb
)
ON CONFLICT (source, external_id) DO UPDATE SET
    canonical_url = EXCLUDED.canonical_url,
    company_name = EXCLUDED.company_name,
    title = EXCLUDED.title,
    description_raw = EXCLUDED.description_raw,
    location = EXCLUDED.location,
    remote_policy = EXCLUDED.remote_policy,
    english_requirement = EXCLUDED.english_requirement,
    company_size_max = EXCLUDED.company_size_max,
    salary_raw = EXCLUDED.salary_raw,
    posted_at = EXCLUDED.posted_at,
    ingested_at = EXCLUDED.ingested_at,
    content_hash = EXCLUDED.content_hash,
    raw_metadata = EXCLUDED.raw_metadata,
    updated_at = now()
WHERE job_postings.content_hash IS DISTINCT FROM EXCLUDED.content_hash
RETURNING (xmax = 0) AS inserted
"""


def _row_to_job(row: asyncpg.Record) -> JobPosting:
    posted_at = row["posted_at"]
    ingested_at = row["ingested_at"]
    metadata = row["raw_metadata"]
    if isinstance(metadata, str):
        metadata = json.loads(metadata)
    return JobPosting(
        source=row["source"],
        external_id=row["external_id"],
        canonical_url=row["canonical_url"],
        company_name=row["company_name"],
        title=row["title"],
        description_raw=row["description_raw"],
        location=row["location"],
        remote_policy=RemotePolicy(row["remote_policy"]),
        english_requirement=EnglishRequirement(row["english_requirement"]),
        company_size_max=row["company_size_max"],
        salary_raw=row["salary_raw"],
        posted_at=ensure_utc(posted_at) if isinstance(posted_at, datetime) else None,
        ingested_at=ensure_utc(ingested_at),
        content_hash=row["content_hash"],
        raw_metadata=dict(metadata or {}),
    )


class PostgresJobRepository:
    """Postgres-backed job store using a unique (source, external_id) constraint."""

    def __init__(self, pool: asyncpg.Pool) -> None:
        self._pool = pool

    async def upsert_many(self, jobs: Sequence[JobPosting]) -> UpsertResult:
        result = UpsertResult()
        async with self._pool.acquire() as connection, connection.transaction():
            for job in jobs:
                row = await connection.fetchrow(
                    _UPSERT_SQL,
                    job.source,
                    job.external_id,
                    job.canonical_url,
                    job.company_name,
                    job.title,
                    job.description_raw,
                    job.location,
                    job.remote_policy.value,
                    job.english_requirement.value,
                    job.company_size_max,
                    job.salary_raw,
                    job.posted_at,
                    job.ingested_at,
                    job.content_hash,
                    json.dumps(job.raw_metadata),
                )
                if row is None:
                    result.skipped += 1
                elif row["inserted"]:
                    result.inserted += 1
                else:
                    result.updated += 1
        return result

    async def list_jobs(self, filters: JobListFilters | None = None) -> list[JobPosting]:
        filters = filters or JobListFilters()
        clauses: list[str] = []
        args: list[Any] = []

        def add_clause(sql: str, value: Any) -> None:
            args.append(value)
            clauses.append(sql.format(idx=len(args)))

        if filters.source:
            add_clause("source = ${idx}", filters.source)
        if filters.remote_policy:
            add_clause("remote_policy = ${idx}", filters.remote_policy)
        if filters.company_name:
            add_clause("company_name ILIKE ${idx}", f"%{filters.company_name}%")
        if filters.query:
            add_clause(
                "(title ILIKE ${idx} OR company_name ILIKE ${idx} OR description_raw ILIKE ${idx})",
                f"%{filters.query}%",
            )

        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        args.extend([filters.limit, filters.offset])
        limit_idx = len(args) - 1
        offset_idx = len(args)
        sql = f"""
            SELECT *
            FROM job_postings
            {where}
            ORDER BY posted_at DESC NULLS LAST, ingested_at DESC
            LIMIT ${limit_idx} OFFSET ${offset_idx}
        """
        async with self._pool.acquire() as connection:
            rows = await connection.fetch(sql, *args)
        return [_row_to_job(row) for row in rows]

    async def count(self) -> int:
        async with self._pool.acquire() as connection:
            value = await connection.fetchval("SELECT COUNT(*) FROM job_postings")
        return int(value or 0)

    async def get_by_key(self, source: str, external_id: str) -> JobPosting | None:
        async with self._pool.acquire() as connection:
            row = await connection.fetchrow(
                """
                SELECT * FROM job_postings
                WHERE source = $1 AND external_id = $2
                """,
                source,
                external_id,
            )
        return _row_to_job(row) if row is not None else None

    async def get_by_public_id(self, job_posting_id: str) -> JobPosting | None:
        try:
            source, external_id = split_job_posting_id(job_posting_id)
        except ValueError:
            return None
        return await self.get_by_key(source, external_id)


async def create_pool(database_url: str) -> asyncpg.Pool:
    """Create an asyncpg pool from a DATABASE_URL."""
    return await asyncpg.create_pool(dsn=database_url, min_size=1, max_size=5)
