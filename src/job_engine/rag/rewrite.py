"""Rewrite a JobCard into targeted experience-retrieval queries."""

from __future__ import annotations

from job_engine.domain.job_card import JobCard


def rewrite_queries(card: JobCard) -> list[str]:
    """Turn role, stack, domain hints, and requirements into retrieval queries."""
    queries: list[str] = []
    _append_unique(queries, card.role_title)
    if card.tech_stack_required:
        _append_unique(queries, " ".join(card.tech_stack_required))
    if card.tech_stack_nice_to_have:
        _append_unique(queries, " ".join(card.tech_stack_nice_to_have))
    domain_query = _domain_query(card)
    if domain_query:
        _append_unique(queries, domain_query)
    for requirement in card.requirements[:4]:
        _append_unique(queries, requirement)
    if card.seniority is not None:
        _append_unique(queries, f"{card.seniority.value} {card.role_title}")
    return queries or [card.role_title]


def _domain_query(card: JobCard) -> str:
    haystack = " ".join(
        [
            card.role_title,
            " ".join(card.tech_stack_required),
            " ".join(card.requirements),
            " ".join(card.responsibilities),
        ]
    ).lower()
    markers = (
        ("fintech", "fintech payments wallet ledger"),
        ("payment", "fintech payments wallet ledger"),
        ("wallet", "fintech payments wallet ledger"),
        ("ledger", "fintech payments wallet ledger"),
        ("backend", "backend api services"),
    )
    for needle, query in markers:
        if needle in haystack:
            return query
    return ""


def _append_unique(queries: list[str], value: str) -> None:
    text = " ".join(value.split())
    if not text:
        return
    key = text.lower()
    if any(existing.lower() == key for existing in queries):
        return
    queries.append(text)
