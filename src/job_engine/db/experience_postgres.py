"""Postgres repository for experience chunks and pgvector embeddings."""

from __future__ import annotations

import json
from collections.abc import Sequence

import asyncpg

from job_engine.rag.models import ExperienceChunk
from job_engine.search.embeddings import vector_literal

_UPSERT_SQL = """
INSERT INTO experience_chunks (
    chunk_id, source_id, section, text, title, organization, domain,
    tech_stack, metrics, token_count, embedding, updated_at
) VALUES (
    $1, $2, $3, $4, $5, $6, $7, $8::jsonb, $9::jsonb, $10, $11::vector, now()
)
ON CONFLICT (chunk_id) DO UPDATE SET
    source_id = EXCLUDED.source_id,
    section = EXCLUDED.section,
    text = EXCLUDED.text,
    title = EXCLUDED.title,
    organization = EXCLUDED.organization,
    domain = EXCLUDED.domain,
    tech_stack = EXCLUDED.tech_stack,
    metrics = EXCLUDED.metrics,
    token_count = EXCLUDED.token_count,
    embedding = EXCLUDED.embedding,
    updated_at = now()
"""


class PostgresExperienceChunkRepository:
    """Postgres-backed experience chunks with 1536-d embeddings."""

    def __init__(self, pool: asyncpg.Pool) -> None:
        self._pool = pool

    async def replace_all(
        self,
        chunks: Sequence[ExperienceChunk],
        embeddings: Sequence[Sequence[float]],
    ) -> None:
        if len(chunks) != len(embeddings):
            raise ValueError("chunks and embeddings must have the same length")
        async with self._pool.acquire() as connection, connection.transaction():
            await connection.execute("DELETE FROM experience_chunks")
            for chunk, embedding in zip(chunks, embeddings, strict=True):
                await connection.execute(
                    _UPSERT_SQL,
                    chunk.chunk_id,
                    chunk.source_id,
                    chunk.section,
                    chunk.text,
                    chunk.title,
                    chunk.organization,
                    chunk.domain,
                    json.dumps(chunk.tech_stack),
                    json.dumps(chunk.metrics),
                    chunk.token_count,
                    vector_literal(list(embedding)),
                )

    async def list_chunks(self) -> list[ExperienceChunk]:
        async with self._pool.acquire() as connection:
            rows = await connection.fetch(
                """
                SELECT chunk_id, source_id, section, text, title, organization, domain,
                       tech_stack, metrics, token_count
                FROM experience_chunks
                ORDER BY chunk_id
                """
            )
        return [_row_to_chunk(row) for row in rows]


def _row_to_chunk(row: asyncpg.Record) -> ExperienceChunk:
    tech_stack = row["tech_stack"]
    metrics = row["metrics"]
    if isinstance(tech_stack, str):
        tech_stack = json.loads(tech_stack)
    if isinstance(metrics, str):
        metrics = json.loads(metrics)
    return ExperienceChunk(
        chunk_id=row["chunk_id"],
        source_id=row["source_id"],
        section=row["section"],
        text=row["text"],
        title=row["title"],
        organization=row["organization"],
        tech_stack=list(tech_stack),
        metrics=list(metrics),
        domain=row["domain"],
        token_count=row["token_count"],
    )
