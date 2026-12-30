"""Okapi BM25 lexical scoring for in-memory keyword retrieval."""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Mapping, Sequence

_K1 = 1.5
_B = 0.75


class BM25Index:
    """Corpus-level BM25 statistics over tokenized documents."""

    def __init__(self, documents: Mapping[str, Sequence[str]]) -> None:
        self._documents = {doc_id: list(tokens) for doc_id, tokens in documents.items()}
        self._doc_len = {doc_id: len(tokens) for doc_id, tokens in self._documents.items()}
        self._avgdl = _average_length(self._doc_len)
        self._df = _document_frequencies(self._documents)
        self._n_docs = len(self._documents)

    def score(self, query_tokens: Sequence[str], doc_id: str) -> float:
        """Return the BM25 score of one document for the query tokens."""
        tokens = self._documents.get(doc_id)
        if tokens is None:
            return 0.0
        frequencies = Counter(tokens)
        score = 0.0
        doc_len = self._doc_len[doc_id]
        for term in query_tokens:
            score += self._term_score(term, frequencies[term], doc_len)
        return score

    def rank(self, query_tokens: Sequence[str], doc_ids: Sequence[str]) -> list[tuple[str, float]]:
        """Return `(doc_id, score)` pairs sorted by descending BM25 score."""
        scored = [(doc_id, self.score(query_tokens, doc_id)) for doc_id in doc_ids]
        scored.sort(key=lambda item: (-item[1], item[0]))
        return scored

    def _term_score(self, term: str, frequency: int, doc_len: int) -> float:
        if frequency <= 0 or self._n_docs == 0:
            return 0.0
        df = self._df.get(term, 0)
        idf = math.log(1.0 + (self._n_docs - df + 0.5) / (df + 0.5))
        denom = frequency + _K1 * (1.0 - _B + _B * (doc_len / self._avgdl))
        return idf * (frequency * (_K1 + 1.0) / denom)


def _average_length(doc_len: Mapping[str, int]) -> float:
    if not doc_len:
        return 1.0
    total = sum(doc_len.values())
    average = total / len(doc_len)
    if math.isclose(average, 0.0):
        return 1.0
    return average


def _document_frequencies(documents: Mapping[str, Sequence[str]]) -> dict[str, int]:
    frequencies: dict[str, int] = {}
    for tokens in documents.values():
        for term in set(tokens):
            frequencies[term] = frequencies.get(term, 0) + 1
    return frequencies
