"""Semantic near-duplicate detection across job sources."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence

from job_engine.domain.job_card import make_job_posting_id
from job_engine.domain.models import JobPosting
from job_engine.domain.text import normalize_for_match
from job_engine.search.embeddings import cosine_similarity
from job_engine.search.models import DuplicateGroup, DuplicateMember
from job_engine.search.tokenize import tokenize

DEFAULT_DEDUP_THRESHOLD = 0.86
_TITLE_JACCARD_MIN = 0.34


def detect_duplicate_groups(
    jobs: Sequence[JobPosting],
    embeddings: Mapping[str, Sequence[float]],
    *,
    threshold: float = DEFAULT_DEDUP_THRESHOLD,
) -> list[DuplicateGroup]:
    """Group near-duplicate postings while preserving every source URL."""
    indexed = [_IndexedJob.from_job(job, embeddings) for job in jobs]
    parent = {item.job_id: item.job_id for item in indexed}

    def find(job_id: str) -> str:
        while parent[job_id] != job_id:
            parent[job_id] = parent[parent[job_id]]
            job_id = parent[job_id]
        return job_id

    def union(left: str, right: str) -> None:
        root_left = find(left)
        root_right = find(right)
        if root_left != root_right:
            parent[root_right] = root_left

    similarities: dict[tuple[str, str], float] = {}
    for index, left in enumerate(indexed):
        for right in indexed[index + 1 :]:
            score = cosine_similarity(left.embedding, right.embedding)
            if score < threshold and not math.isclose(score, threshold):
                continue
            if not _company_or_title_signal(left, right):
                continue
            union(left.job_id, right.job_id)
            similarities[(left.job_id, right.job_id)] = score
            similarities[(right.job_id, left.job_id)] = score

    clusters: dict[str, list[_IndexedJob]] = {}
    for item in indexed:
        clusters.setdefault(find(item.job_id), []).append(item)

    groups: list[DuplicateGroup] = []
    for members in clusters.values():
        if len(members) < 2:
            continue
        members_sorted = sorted(members, key=lambda item: (item.job.source, item.job.external_id))
        canonical = members_sorted[0]
        group_members = [
            DuplicateMember(
                job_id=item.job_id,
                source=item.job.source,
                external_id=item.job.external_id,
                canonical_url=item.job.canonical_url,
                title=item.job.title,
                company_name=item.job.company_name,
                similarity_to_canonical=(
                    1.0
                    if item.job_id == canonical.job_id
                    else similarities.get((canonical.job_id, item.job_id), 0.0)
                ),
            )
            for item in members_sorted
        ]
        groups.append(
            DuplicateGroup(
                group_id=f"dup-{canonical.job_id}",
                canonical_job_id=canonical.job_id,
                members=group_members,
            )
        )
    groups.sort(key=lambda group: group.group_id)
    return groups


class _IndexedJob:
    def __init__(self, job: JobPosting, job_id: str, embedding: Sequence[float]) -> None:
        self.job = job
        self.job_id = job_id
        self.embedding = list(embedding)
        self.company = normalize_for_match(job.company_name)
        self.title_tokens = set(tokenize(job.title))

    @classmethod
    def from_job(
        cls,
        job: JobPosting,
        embeddings: Mapping[str, Sequence[float]],
    ) -> _IndexedJob:
        job_id = make_job_posting_id(job.source, job.external_id)
        embedding = embeddings.get(job_id)
        if embedding is None:
            raise KeyError(f"Missing embedding for {job_id}")
        return cls(job, job_id, embedding)


def _company_or_title_signal(left: _IndexedJob, right: _IndexedJob) -> bool:
    same_company = left.company == right.company
    nested_company = left.company in right.company or right.company in left.company
    if left.company and right.company and (same_company or nested_company):
        return True
    jaccard = _jaccard(left.title_tokens, right.title_tokens)
    return jaccard > _TITLE_JACCARD_MIN or math.isclose(jaccard, _TITLE_JACCARD_MIN)


def _jaccard(left: set[str], right: set[str]) -> float:
    if not left or not right:
        return 0.0
    union = left | right
    if not union:
        return 0.0
    return len(left & right) / len(union)
