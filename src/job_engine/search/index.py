"""Hybrid search index protocol shared by in-memory and Postgres stores."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol

from job_engine.domain.models import JobPosting
from job_engine.search.models import RetrievalMode, SearchHit


class HybridSearchIndex(Protocol):
    """Keyword, dense, and hybrid retrieval over indexed job postings."""

    async def upsert(
        self,
        jobs: Sequence[JobPosting],
        embeddings: Sequence[Sequence[float]],
    ) -> None:
        """Insert or replace postings and their embedding vectors."""

    async def search(
        self,
        query: str,
        query_embedding: Sequence[float],
        *,
        mode: RetrievalMode,
        top_k: int,
        allowed_ids: set[str] | None = None,
    ) -> list[SearchHit]:
        """Return ranked hits for one retrieval mode."""

    async def embeddings_by_id(self) -> dict[str, list[float]]:
        """Return stored embeddings keyed by public job id."""
