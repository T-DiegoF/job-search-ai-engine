"""Postgres hybrid index using tsvector GIN search and pgvector HNSW cosine."""

from __future__ import annotations

import json
import math
from collections.abc import Sequence
from datetime import datetime
from typing import Any

import asyncpg

from job_engine.domain.job_card import make_job_posting_id
from job_engine.domain.models import EnglishRequirement, JobPosting, RemotePolicy
from job_engine.domain.text import ensure_utc
from job_engine.search.embeddings import vector_literal
from job_engine.search.models import RetrievalMode, SearchHit
from job_engine.search.rrf import rank_ids_by_score, reciprocal_rank_fusion

_UPSERT_EMBEDDING_SQL = """
INSERT INTO job_embeddings (job_id, embedding, model, content_hash, updated_at)
SELECT id, $3::vector, $4, $5, now()
FROM job_postings
WHERE source = $1 AND external_id = $2
ON CONFLICT (job_id) DO UPDATE SET
    embedding = EXCLUDED.embedding,
    model = EXCLUDED.model,
    content_hash = EXCLUDED.content_hash,
    updated_at = now()
"""


class PostgresHybridSearchIndex:
    """Postgres-backed keyword, dense, and hybrid retrieval."""

    def __init__(self, pool: asyncpg.Pool, *, model: str) -> None:
        self._pool = pool
        self._model = model

    async def upsert(
        self,
        jobs: Sequence[JobPosting],
        embeddings: Sequence[Sequence[float]],
    ) -> None:
        if len(jobs) != len(embeddings):
            raise ValueError("jobs and embeddings must have the same length")
        async with self._pool.acquire() as connection, connection.transaction():
            for job, embedding in zip(jobs, embeddings, strict=True):
                await connection.execute(
                    _UPSERT_EMBEDDING_SQL,
                    job.source,
                    job.external_id,
                    vector_literal(embedding),
                    self._model,
                    job.content_hash,
                )

    async def search(
        self,
        query: str,
        query_embedding: Sequence[float],
        *,
        mode: RetrievalMode,
        top_k: int,
        allowed_ids: set[str] | None = None,
    ) -> list[SearchHit]:
        rows = await self._load_rows()
        filtered = [row for row in rows if _row_allowed(row, allowed_ids)]
        if not filtered or top_k <= 0:
            return []
        keyword_scores = await self._keyword_scores(query, allowed_ids)
        vector_scores = await self._vector_scores(query_embedding, allowed_ids)
        jobs = {_public_id(row): _row_to_job(row) for row in filtered}
        for job_id in jobs:
            keyword_scores.setdefault(job_id, 0.0)
            vector_scores.setdefault(job_id, 0.0)
        keyword_ranking = rank_ids_by_score(
            {
                job_id: score
                for job_id, score in keyword_scores.items()
                if score > 0.0 and not math.isclose(score, 0.0)
            }
        )
        vector_ranking = rank_ids_by_score(vector_scores)
        hybrid_scores = reciprocal_rank_fusion([keyword_ranking, vector_ranking])
        ordered = _order_ids(mode, keyword_scores, vector_scores, hybrid_scores)
        hits: list[SearchHit] = []
        for rank, job_id in enumerate(ordered[:top_k], start=1):
            job = jobs.get(job_id)
            if job is None:
                continue
            hits.append(
                SearchHit(
                    job=job,
                    keyword_score=keyword_scores.get(job_id, 0.0),
                    vector_score=vector_scores.get(job_id, 0.0),
                    hybrid_score=hybrid_scores.get(job_id, 0.0),
                    rank=rank,
                )
            )
        return hits

    async def embeddings_by_id(self) -> dict[str, list[float]]:
        async with self._pool.acquire() as connection:
            rows = await connection.fetch(
                """
                SELECT p.source, p.external_id, e.embedding::text AS embedding
                FROM job_embeddings e
                JOIN job_postings p ON p.id = e.job_id
                """
            )
        return {_public_id(row): _parse_vector(row["embedding"]) for row in rows}

    async def _load_rows(self) -> list[asyncpg.Record]:
        async with self._pool.acquire() as connection:
            return list(await connection.fetch("SELECT * FROM job_postings"))

    async def _keyword_scores(
        self,
        query: str,
        allowed_ids: set[str] | None,
    ) -> dict[str, float]:
        async with self._pool.acquire() as connection:
            rows = await connection.fetch(
                """
                SELECT source, external_id,
                       ts_rank_cd(search_vector, plainto_tsquery('simple', $1)) AS score
                FROM job_postings
                WHERE search_vector @@ plainto_tsquery('simple', $1)
                """,
                query,
            )
        scores: dict[str, float] = {}
        for row in rows:
            job_id = _public_id(row)
            if allowed_ids is None or job_id in allowed_ids:
                scores[job_id] = float(row["score"] or 0.0)
        return scores

    async def _vector_scores(
        self,
        query_embedding: Sequence[float],
        allowed_ids: set[str] | None,
    ) -> dict[str, float]:
        async with self._pool.acquire() as connection:
            rows = await connection.fetch(
                """
                SELECT p.source, p.external_id,
                       1 - (e.embedding <=> $1::vector) AS score
                FROM job_embeddings e
                JOIN job_postings p ON p.id = e.job_id
                ORDER BY e.embedding <=> $1::vector
                """,
                vector_literal(query_embedding),
            )
        scores: dict[str, float] = {}
        for row in rows:
            job_id = _public_id(row)
            if allowed_ids is None or job_id in allowed_ids:
                scores[job_id] = float(row["score"] or 0.0)
        return scores


def _public_id(row: asyncpg.Record) -> str:
    return make_job_posting_id(row["source"], row["external_id"])


def _row_allowed(row: asyncpg.Record, allowed_ids: set[str] | None) -> bool:
    return allowed_ids is None or _public_id(row) in allowed_ids


def _parse_vector(raw: object) -> list[float]:
    if isinstance(raw, list):
        return [float(item) for item in raw]
    text = str(raw).strip()
    if text.startswith("[") and text.endswith("]"):
        body = text[1:-1].strip()
        if not body:
            return []
        return [float(part) for part in body.split(",")]
    raise ValueError("Unable to parse pgvector embedding payload")


def _row_to_job(row: asyncpg.Record) -> JobPosting:
    posted_at = row["posted_at"]
    ingested_at = row["ingested_at"]
    metadata = row["raw_metadata"]
    if isinstance(metadata, str):
        metadata = json.loads(metadata)
    payload: dict[str, Any] = {
        "source": row["source"],
        "external_id": row["external_id"],
        "canonical_url": row["canonical_url"],
        "company_name": row["company_name"],
        "title": row["title"],
        "description_raw": row["description_raw"],
        "location": row["location"],
        "remote_policy": RemotePolicy(row["remote_policy"]),
        "english_requirement": EnglishRequirement(row["english_requirement"]),
        "company_size_max": row["company_size_max"],
        "salary_raw": row["salary_raw"],
        "posted_at": ensure_utc(posted_at) if isinstance(posted_at, datetime) else None,
        "ingested_at": ensure_utc(ingested_at),
        "content_hash": row["content_hash"],
        "raw_metadata": dict(metadata or {}),
    }
    return JobPosting.model_validate(payload)


def _order_ids(
    mode: RetrievalMode,
    keyword_scores: dict[str, float],
    vector_scores: dict[str, float],
    hybrid_scores: dict[str, float],
) -> list[str]:
    if mode == "keyword":
        ranking = rank_ids_by_score(
            {
                job_id: score
                for job_id, score in keyword_scores.items()
                if score > 0.0 and not math.isclose(score, 0.0)
            }
        )
        return ranking or rank_ids_by_score(keyword_scores)
    if mode == "vector":
        return rank_ids_by_score(vector_scores)
    return rank_ids_by_score(hybrid_scores)
