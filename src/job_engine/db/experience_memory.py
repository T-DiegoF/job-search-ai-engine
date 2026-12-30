"""In-memory experience-chunk repository for tests and fixture runs."""

from __future__ import annotations

from collections.abc import Sequence

from job_engine.rag.models import ExperienceChunk


class InMemoryExperienceChunkRepository:
    """Process-local chunk store used when Postgres is unavailable."""

    def __init__(self) -> None:
        self._chunks: dict[str, ExperienceChunk] = {}
        self._embeddings: dict[str, list[float]] = {}

    async def replace_all(
        self,
        chunks: Sequence[ExperienceChunk],
        embeddings: Sequence[Sequence[float]],
    ) -> None:
        if len(chunks) != len(embeddings):
            raise ValueError("chunks and embeddings must have the same length")
        self._chunks = {chunk.chunk_id: chunk for chunk in chunks}
        self._embeddings = {
            chunk.chunk_id: list(vector) for chunk, vector in zip(chunks, embeddings, strict=True)
        }

    async def list_chunks(self) -> list[ExperienceChunk]:
        return [self._chunks[key] for key in sorted(self._chunks)]

    def embedding_for(self, chunk_id: str) -> list[float] | None:
        """Return a stored embedding when present."""
        vector = self._embeddings.get(chunk_id)
        return list(vector) if vector is not None else None
