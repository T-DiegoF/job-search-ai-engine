"""Module 4 embeddings, hybrid search, reranking, and semantic deduplication."""

from job_engine.search.models import CandidateProfile, RankedJobResult
from job_engine.search.service import SearchService

__all__ = ["CandidateProfile", "RankedJobResult", "SearchService"]
