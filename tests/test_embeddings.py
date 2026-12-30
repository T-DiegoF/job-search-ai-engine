"""Embedding provider, cosine similarity, and bilingual concept tests."""

from __future__ import annotations

import math

import httpx
import pytest

from job_engine.search.embeddings import (
    DeterministicSemanticEmbedder,
    EmbeddingError,
    OpenAIEmbeddingProvider,
    cosine_similarity,
    l2_norm,
    l2_normalize,
)


def test_l2_normalize_and_cosine_identity() -> None:
    vector = l2_normalize([3.0, 4.0])
    assert math.isclose(l2_norm(vector), 1.0)
    assert math.isclose(cosine_similarity(vector, vector), 1.0)
    assert math.isclose(cosine_similarity([0.0, 0.0], [1.0, 0.0]), 0.0)


def test_cosine_rejects_mismatched_dimensions() -> None:
    with pytest.raises(ValueError, match="equal length"):
        cosine_similarity([1.0], [1.0, 0.0])


async def test_deterministic_embedder_maps_bilingual_backend_concepts_close() -> None:
    embedder = DeterministicSemanticEmbedder()
    left, right, unrelated = await embedder.embed(
        [
            "NestJS / Node.js / TypeScript backend",
            "API REST microservicios fintech",
            "React frontend designer",
        ]
    )
    related = cosine_similarity(left, right)
    distant = cosine_similarity(left, unrelated)
    assert related > distant
    assert related > 0.55
    assert math.isclose(l2_norm(left), 1.0)


async def test_openai_embedding_provider_reads_batched_vectors() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        payload = request.read()
        assert b"text-embedding-3-small" in payload
        vector = [0.0] * 1536
        vector[0] = 3.0
        vector[1] = 4.0
        return httpx.Response(
            200,
            json={"data": [{"index": 0, "embedding": vector}]},
        )

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    provider = OpenAIEmbeddingProvider("test-key", client=client)
    try:
        vectors = await provider.embed(["backend engineer"])
    finally:
        await provider.aclose()
        await client.aclose()
    assert len(vectors) == 1
    assert math.isclose(l2_norm(vectors[0]), 1.0)
    assert math.isclose(vectors[0][0], 0.6)
    assert math.isclose(vectors[0][1], 0.8)


async def test_openai_embedding_provider_requires_api_key() -> None:
    with pytest.raises(EmbeddingError, match="OPENAI_API_KEY"):
        OpenAIEmbeddingProvider("")
