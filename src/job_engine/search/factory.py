"""Build embedding providers and hybrid indexes from settings."""

from __future__ import annotations

import asyncpg

from job_engine.config import Settings
from job_engine.search.embeddings import (
    DeterministicSemanticEmbedder,
    EmbeddingProvider,
    OpenAIEmbeddingProvider,
)
from job_engine.search.index import HybridSearchIndex
from job_engine.search.memory import InMemoryHybridSearchIndex
from job_engine.search.postgres import PostgresHybridSearchIndex


def build_embedding_provider(settings: Settings) -> EmbeddingProvider:
    """Create the configured embedder. Offline mode never requires API keys."""
    provider = settings.embedding_provider.lower()
    if provider in {"deterministic", "offline", "mock", "fixture"}:
        return DeterministicSemanticEmbedder()
    if provider == "openai":
        if not settings.openai_api_key:
            return DeterministicSemanticEmbedder()
        return OpenAIEmbeddingProvider(
            settings.openai_api_key,
            model=settings.embedding_model,
            dimensions=settings.embedding_dimensions,
            timeout_seconds=settings.llm_timeout_seconds,
        )
    return DeterministicSemanticEmbedder()


def build_search_index(
    settings: Settings,
    embedder: EmbeddingProvider,
    *,
    pool: asyncpg.Pool | None = None,
) -> HybridSearchIndex:
    """Return a Postgres index when a pool is available, otherwise in-memory."""
    del settings
    if pool is not None:
        return PostgresHybridSearchIndex(pool, model=embedder.model)
    return InMemoryHybridSearchIndex()
