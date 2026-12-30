"""BM25, cosine retrieval, RRF hybrid fusion, and hard-filter pre-filtering."""

from __future__ import annotations

import math

from job_engine.db.memory import InMemoryJobRepository
from job_engine.filters.engine import HardFilterEngine
from job_engine.search.bm25 import BM25Index
from job_engine.search.embeddings import DeterministicSemanticEmbedder, cosine_similarity
from job_engine.search.memory import InMemoryHybridSearchIndex
from job_engine.search.rrf import reciprocal_rank_fusion
from job_engine.search.service import SearchService
from job_engine.search.tokenize import tokenize
from tests.helpers import make_job


def test_bm25_ranks_exact_term_overlap_first() -> None:
    index = BM25Index(
        {
            "match": tokenize("NestJS Node.js TypeScript backend engineer"),
            "miss": tokenize("React frontend designer"),
        }
    )
    ranking = index.rank(tokenize("NestJS TypeScript backend"), ["match", "miss"])
    assert ranking[0][0] == "match"
    assert ranking[0][1] > ranking[1][1]


def test_rrf_promotes_documents_that_rank_well_in_both_lists() -> None:
    scores = reciprocal_rank_fusion(
        [
            ["a", "b", "c"],
            ["b", "a", "d"],
        ]
    )
    assert scores["a"] > scores["c"]
    assert scores["b"] > scores["d"]
    assert math.isclose(scores["a"], scores["b"])


async def test_vector_search_retrieves_semantic_match_without_keyword_overlap() -> None:
    embedder = DeterministicSemanticEmbedder()
    index = InMemoryHybridSearchIndex()
    semantic = make_job(
        external_id="semantic",
        title="Ingeniero de APIs REST y microservicios",
        description_raw="APIs REST y microservicios para pagos digitales. Remoto LATAM.",
        canonical_url="https://example.com/jobs/semantic",
    )
    lexical = make_job(
        external_id="lexical",
        title="NestJS Node.js TypeScript backend engineer",
        description_raw="NestJS Node.js TypeScript backend. Remote LATAM.",
        canonical_url="https://example.com/jobs/lexical",
    )
    frontend = make_job(
        external_id="frontend",
        title="React frontend designer",
        description_raw="Design React screens. Remote LATAM.",
        canonical_url="https://example.com/jobs/frontend",
    )
    jobs = [semantic, lexical, frontend]
    documents = [f"{job.title}\n{job.description_raw}" for job in jobs]
    embeddings = await embedder.embed(documents)
    await index.upsert(jobs, embeddings)
    query = "NestJS Node.js TypeScript backend"
    query_embedding = (await embedder.embed([query]))[0]
    vector_hits = await index.search(
        query, query_embedding, mode="vector", top_k=3, allowed_ids=None
    )
    vector_ids = [hit.job.external_id for hit in vector_hits]
    assert "semantic" in vector_ids
    semantic_score = cosine_similarity(
        query_embedding,
        embeddings[0],
    )
    frontend_score = cosine_similarity(query_embedding, embeddings[2])
    assert semantic_score > frontend_score

    keyword_hits = await index.search(
        query, query_embedding, mode="keyword", top_k=3, allowed_ids=None
    )
    assert keyword_hits[0].job.external_id == "lexical"
    hybrid_hits = await index.search(
        query, query_embedding, mode="hybrid", top_k=3, allowed_ids=None
    )
    hybrid_ids = [hit.job.external_id for hit in hybrid_hits]
    assert "lexical" in hybrid_ids
    assert "semantic" in hybrid_ids


async def test_search_service_hard_filters_remove_onsite_roles(
    memory_repo: InMemoryJobRepository,
) -> None:
    repo = memory_repo
    remote = make_job(
        external_id="remote-1", title="Backend engineer", canonical_url="https://example.com/r"
    )
    onsite = make_job(
        external_id="onsite-1",
        title="Backend engineer onsite",
        remote_policy="onsite",
        location="Buenos Aires, Argentina",
        description_raw="Onsite backend role in Buenos Aires.",
        canonical_url="https://example.com/o",
    )
    await repo.upsert_many([remote, onsite])
    embedder = DeterministicSemanticEmbedder()
    service = SearchService(
        repo,
        embedder,
        InMemoryHybridSearchIndex(),
        filter_engine=HardFilterEngine(),
    )
    results = await service.ranked_search(
        mode="hybrid",
        top_k=5,
        apply_hard_filters=True,
        rerank=True,
    )
    ids = {item.job.external_id for item in results}
    assert "remote-1" in ids
    assert "onsite-1" not in ids
