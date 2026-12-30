"""Experience-chunk repository protocol."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol

from job_engine.rag.models import ExperienceChunk


class ExperienceChunkRepository(Protocol):
    """Async persistence API for chunked experience records."""

    async def replace_all(
        self,
        chunks: Sequence[ExperienceChunk],
        embeddings: Sequence[Sequence[float]],
    ) -> None:
        """Replace the stored chunk set and embeddings."""

    async def list_chunks(self) -> list[ExperienceChunk]:
        """Return every stored experience chunk."""
