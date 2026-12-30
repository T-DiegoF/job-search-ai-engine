"""In-memory hybrid index that mirrors the Postgres retrieval contract."""

from __future__ import annotations

import math
from collections.abc import Sequence

from job_engine.domain.job_card import make_job_posting_id
from job_engine.domain.models import JobPosting
from job_engine.search.bm25 import BM25Index
from job_engine.search.embeddings import cosine_similarity
from job_engine.search.models import RetrievalMode, SearchHit
from job_engine.search.rrf import rank_ids_by_score, reciprocal_rank_fusion
from job_engine.search.tokenize import job_document_text, tokenize


class InMemoryHybridSearchIndex:
    """Process-local BM25 + cosine + RRF index used by CI and fixture runs."""

    def __init__(self) -> None:
        self._jobs: dict[str, JobPosting] = {}
        self._embeddings: dict[str, list[float]] = {}
        self._tokens: dict[str, list[str]] = {}
        self._bm25 = BM25Index({})

    async def upsert(
        self,
        jobs: Sequence[JobPosting],
        embeddings: Sequence[Sequence[float]],
    ) -> None:
        if len(jobs) != len(embeddings):
            raise ValueError("jobs and embeddings must have the same length")
        for job, embedding in zip(jobs, embeddings, strict=True):
            job_id = make_job_posting_id(job.source, job.external_id)
            document = job_document_text(
                title=job.title,
                company_name=job.company_name,
                description_raw=job.description_raw,
                location=job.location,
            )
            self._jobs[job_id] = job
            self._embeddings[job_id] = list(embedding)
            self._tokens[job_id] = tokenize(document)
        self._bm25 = BM25Index(self._tokens)

    async def search(
        self,
        query: str,
        query_embedding: Sequence[float],
        *,
        mode: RetrievalMode,
        top_k: int,
        allowed_ids: set[str] | None = None,
    ) -> list[SearchHit]:
        candidate_ids = self._candidate_ids(allowed_ids)
        if not candidate_ids or top_k <= 0:
            return []
        keyword_scores = dict(self._bm25.rank(tokenize(query), candidate_ids))
        vector_scores = {
            job_id: cosine_similarity(query_embedding, self._embeddings[job_id])
            for job_id in candidate_ids
        }
        keyword_ranking = _positive_ranking(keyword_scores)
        vector_ranking = rank_ids_by_score(vector_scores)
        hybrid_scores = reciprocal_rank_fusion([keyword_ranking, vector_ranking])
        ordered = _order_ids(mode, keyword_scores, vector_scores, hybrid_scores, candidate_ids)
        hits: list[SearchHit] = []
        for rank, job_id in enumerate(ordered[:top_k], start=1):
            hits.append(
                SearchHit(
                    job=self._jobs[job_id],
                    keyword_score=keyword_scores.get(job_id, 0.0),
                    vector_score=vector_scores.get(job_id, 0.0),
                    hybrid_score=hybrid_scores.get(job_id, 0.0),
                    rank=rank,
                )
            )
        return hits

    async def embeddings_by_id(self) -> dict[str, list[float]]:
        return {job_id: list(vector) for job_id, vector in self._embeddings.items()}

    def _candidate_ids(self, allowed_ids: set[str] | None) -> list[str]:
        ids = list(self._jobs)
        if allowed_ids is None:
            return ids
        return [job_id for job_id in ids if job_id in allowed_ids]


def _positive_ranking(scores: dict[str, float]) -> list[str]:
    positive = {
        doc_id: score
        for doc_id, score in scores.items()
        if score > 0.0 and not math.isclose(score, 0.0)
    }
    return rank_ids_by_score(positive)


def _order_ids(
    mode: RetrievalMode,
    keyword_scores: dict[str, float],
    vector_scores: dict[str, float],
    hybrid_scores: dict[str, float],
    candidate_ids: Sequence[str],
) -> list[str]:
    if mode == "keyword":
        ranking = _positive_ranking(keyword_scores)
        return ranking or list(candidate_ids)
    if mode == "vector":
        return rank_ids_by_score(vector_scores)
    return rank_ids_by_score(hybrid_scores)
