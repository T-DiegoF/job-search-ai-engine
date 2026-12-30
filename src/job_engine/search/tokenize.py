"""Lexical tokenization shared by BM25 and the deterministic embedder."""

from __future__ import annotations

import re

from job_engine.domain.text import html_to_text, normalize_for_match

_TOKEN_RE = re.compile(r"[a-z0-9]+(?:\.[a-z0-9]+)?")
_STOPWORDS = frozenset(
    {
        "a",
        "an",
        "and",
        "or",
        "the",
        "to",
        "of",
        "in",
        "on",
        "for",
        "with",
        "from",
        "by",
        "as",
        "at",
        "is",
        "are",
        "be",
        "this",
        "that",
        "we",
        "you",
        "our",
        "el",
        "la",
        "los",
        "las",
        "de",
        "del",
        "y",
        "o",
        "en",
        "un",
        "una",
        "para",
        "por",
        "con",
        "se",
        "su",
        "al",
    }
)


def tokenize(text: str) -> list[str]:
    """Lowercase, strip accents, and split text into searchable tokens."""
    normalized = normalize_for_match(html_to_text(text))
    tokens: list[str] = []
    for raw in _TOKEN_RE.findall(normalized):
        token = raw.replace(".", "")
        if token and token not in _STOPWORDS:
            tokens.append(token)
    return tokens


def job_document_text(
    *,
    title: str,
    company_name: str,
    description_raw: str,
    location: str | None = None,
) -> str:
    """Build the canonical document string used for indexing and embedding."""
    parts = [title, company_name, location or "", html_to_text(description_raw)]
    return "\n".join(part for part in parts if part)
