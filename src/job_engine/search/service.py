"""Orchestrate indexing, hybrid retrieval, reranking, and duplicate detection."""

from __future__ import annotations

from datetime import datetime

from job_engine.db.repository import JobListFilters, JobRepository
from job_engine.domain.job_card import make_job_posting_id
from job_engine.domain.models import JobPosting
from job_engine.filters.engine import HardFilterEngine
from job_engine.search.dedup import detect_duplicate_groups
from job_engine.search.embeddings import EmbeddingProvider
from job_engine.search.index import HybridSearchIndex
from job_engine.search.models import (
    CandidateProfile,
    DuplicateGroup,
    RankedJobResult,
    RetrievalMode,
    default_candidate_profile,
)
from job_engine.search.reranker import hits_as_ranked, rerank_hits
from job_engine.search.tokenize import job_document_text


class SearchService:
    """Index stored postings and serve ranked search plus duplicate groups."""

    def __init__(
        self,
        repository: JobRepository,
        embedder: EmbeddingProvider,
        index: HybridSearchIndex,
        *,
        filter_engine: HardFilterEngine | None = None,
        profile: CandidateProfile | None = None,
        now: datetime | None = None,
    ) -> None:
        self._repository = repository
        self._embedder = embedder
        self._index = index
        self._filter_engine = filter_engine or HardFilterEngine(now=now)
        self._profile = profile or default_candidate_profile()
        self._indexed_count = -1

    async def ensure_indexed(self) -> list[JobPosting]:
        """Embed and upsert every stored posting when the corpus changed."""
        jobs = await self._repository.list_jobs(JobListFilters(limit=500, offset=0))
        if len(jobs) == self._indexed_count and self._indexed_count >= 0:
            return jobs
        if jobs:
            documents = [
                job_document_text(
                    title=job.title,
                    company_name=job.company_name,
                    description_raw=job.description_raw,
                    location=job.location,
                )
                for job in jobs
            ]
            embeddings = await self._embedder.embed(documents)
            await self._index.upsert(jobs, embeddings)
        self._indexed_count = len(jobs)
        return jobs

    async def ranked_search(
        self,
        *,
        mode: RetrievalMode = "hybrid",
        top_k: int = 10,
        apply_hard_filters: bool = True,
        rerank: bool = True,
        query: str | None = None,
    ) -> list[RankedJobResult]:
        """Retrieve and optionally rerank postings for the candidate profile."""
        jobs = await self.ensure_indexed()
        allowed_ids = self._allowed_ids(jobs, apply_hard_filters)
        query_text = query or self._profile.profile_document()
        query_embedding = (await self._embedder.embed([query_text]))[0]
        fetch_k = max(top_k * 3, top_k)
        hits = await self._index.search(
            query_text,
            query_embedding,
            mode=mode,
            top_k=fetch_k,
            allowed_ids=allowed_ids,
        )
        if rerank:
            ranked = rerank_hits(hits, self._profile)[:top_k]
        else:
            ranked = hits_as_ranked(hits)[:top_k]
        return [
            item.model_copy(
                update={
                    "rank": rank,
                    "passed_filters": (
                        None
                        if not apply_hard_filters
                        else self._filter_engine.evaluate(item.job).passed
                    ),
                }
            )
            for rank, item in enumerate(ranked, start=1)
        ]

    async def duplicate_groups(self) -> list[DuplicateGroup]:
        """Return semantic near-duplicate groups across sources."""
        jobs = await self.ensure_indexed()
        embeddings = await self._index.embeddings_by_id()
        return detect_duplicate_groups(jobs, embeddings)

    def _allowed_ids(self, jobs: list[JobPosting], apply_hard_filters: bool) -> set[str] | None:
        if not apply_hard_filters:
            return None
        allowed: set[str] = set()
        for job in jobs:
            if self._filter_engine.evaluate(job).passed:
                allowed.add(make_job_posting_id(job.source, job.external_id))
        return allowed
