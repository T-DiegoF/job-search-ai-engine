"""Embedding providers, cosine similarity, and L2-normalized vector helpers."""

from __future__ import annotations

import hashlib
import itertools
import math
from collections.abc import Sequence
from typing import Any, Protocol

import httpx

from job_engine.domain.text import html_to_text, normalize_for_match
from job_engine.search.tokenize import tokenize

EMBEDDING_DIMENSIONS = 1536
OPENAI_EMBEDDING_MODEL = "text-embedding-3-small"
OPENAI_EMBEDDINGS_URL = "https://api.openai.com/v1/embeddings"
DETERMINISTIC_MODEL = "deterministic-semantic-v1"

_CONCEPT_DIM = 96
_LEXICAL_DIM = 800
_CHAR_DIM = 640
_CONCEPT_WEIGHT = 1.4
_CLUSTER_WEIGHT = 1.8
_UNIGRAM_WEIGHT = 0.30
_BIGRAM_WEIGHT = 0.18
_CHAR_WEIGHT = 0.07

_CONCEPTS: dict[str, tuple[str, ...]] = {
    "backend": ("backend", "back-end", "back end", "server-side", "server side", "lado servidor"),
    "nodejs": ("node.js", "nodejs", "node js"),
    "nestjs": ("nestjs", "nest.js", "nest js"),
    "typescript": ("typescript", "type script"),
    "javascript": ("javascript",),
    "python": ("python",),
    "django": ("django",),
    "fastapi": ("fastapi", "fast api"),
    "postgres": ("postgresql", "postgres", "psql"),
    "mongodb": ("mongodb", "mongo db", "mongo"),
    "redis": ("redis",),
    "aws": ("amazon web services", "aws"),
    "api": ("restful", "rest api", "apis", "api", "rest"),
    "microservices": ("microservices", "microservice", "microservicios", "microservicio"),
    "fintech": (
        "fintech",
        "pagos digitales",
        "digital payments",
        "payments",
        "payment",
        "pagos",
        "banking",
        "banca",
        "financiero",
        "financial",
    ),
    "remote": (
        "fully remote",
        "100% remote",
        "100 remoto",
        "trabajo remoto",
        "remote",
        "remoto",
    ),
    "latam": ("latin america", "latinoamerica", "south america", "argentina", "latam"),
    "frontend": ("frontend", "front-end", "front end", "react", "vue", "angular"),
    "data": ("data engineer", "data science", "machine learning", "analytics"),
    "mobile": ("react native", "android", "ios", "mobile"),
    "english_low": ("intermediate english", "ingles intermedio", "english b1", "ingles b1"),
    "english_high": ("advanced english", "ingles avanzado", "fluent english", "english c1"),
    "developer": (
        "desarrollador",
        "desarrolladora",
        "developer",
        "engineer",
        "ingeniero",
        "ingeniera",
    ),
    "recruiting": ("technical recruiter", "recruiter", "recruiting", "talent acquisition"),
    "writing": ("technical writer", "redactor de contenidos", "redactor", "copywriter"),
    "support": ("support engineer", "customer support", "soporte tecnico"),
    "qa": ("qa analyst", "quality assurance", "tester", "qa engineer"),
    "sales": ("account executive", "sales executive", "account manager"),
    "advocacy": ("developer advocate", "developer relations", "devrel"),
}

_CLUSTERS: dict[str, tuple[str, ...]] = {
    "backend_engineering": (
        "backend",
        "nodejs",
        "nestjs",
        "typescript",
        "javascript",
        "python",
        "django",
        "fastapi",
        "postgres",
        "mongodb",
        "redis",
        "aws",
        "api",
        "microservices",
    ),
    "product_domain": ("fintech",),
    "work_setup": ("remote", "latam"),
    "frontend_engineering": ("frontend",),
    "data_engineering": ("data",),
    "mobile_engineering": ("mobile",),
    "non_engineering_role": (
        "recruiting",
        "writing",
        "support",
        "qa",
        "sales",
        "advocacy",
    ),
}

_CONCEPT_INDEX = {name: index for index, name in enumerate(_CONCEPTS)}
_CLUSTER_INDEX = {name: 40 + index for index, name in enumerate(_CLUSTERS)}


class EmbeddingError(Exception):
    """Raised when an embedding provider cannot return vectors."""


class EmbeddingProvider(Protocol):
    """Async adapter that turns text into L2-normalized embedding vectors."""

    name: str
    model: str
    dimensions: int

    async def embed(self, texts: Sequence[str]) -> list[list[float]]:
        """Return one embedding per input text."""

    async def aclose(self) -> None:
        """Release network resources held by the adapter."""


def l2_norm(vector: Sequence[float]) -> float:
    """Return the Euclidean norm of a vector."""
    return math.sqrt(sum(value * value for value in vector))


def l2_normalize(vector: Sequence[float]) -> list[float]:
    """Return an L2-normalized copy. A zero vector stays zero."""
    norm = l2_norm(vector)
    if math.isclose(norm, 0.0):
        return [0.0 for _ in vector]
    return [value / norm for value in vector]


def cosine_similarity(left: Sequence[float], right: Sequence[float]) -> float:
    """Return cosine similarity for two equal-length vectors."""
    if len(left) != len(right):
        raise ValueError("cosine similarity requires vectors of equal length")
    left_norm = l2_norm(left)
    right_norm = l2_norm(right)
    if math.isclose(left_norm, 0.0) or math.isclose(right_norm, 0.0):
        return 0.0
    dot = sum(a * b for a, b in zip(left, right, strict=True))
    return dot / (left_norm * right_norm)


def vector_literal(vector: Sequence[float]) -> str:
    """Format a vector as a pgvector literal."""
    return "[" + ",".join(f"{value:.8f}" for value in vector) + "]"


def _bucket(token: str, size: int) -> int:
    digest = hashlib.sha256(token.encode("utf-8")).digest()
    return int.from_bytes(digest[:4], "big") % size


def detect_concepts(text: str) -> set[str]:
    """Return concept ids activated by bilingual synonyms in `text`."""
    normalized = normalize_for_match(html_to_text(text))
    tokens = set(tokenize(normalized))
    found: set[str] = set()
    for concept, phrases in _CONCEPTS.items():
        if _concept_matches(phrases, normalized, tokens):
            found.add(concept)
    return found


def _concept_matches(
    phrases: tuple[str, ...],
    normalized: str,
    tokens: set[str],
) -> bool:
    return any(_phrase_matches(phrase, normalized, tokens) for phrase in phrases)


def _phrase_matches(phrase: str, normalized: str, tokens: set[str]) -> bool:
    if " " in phrase or "." in phrase or "-" in phrase or "%" in phrase:
        return phrase in normalized
    compact = phrase.replace(".", "")
    return phrase in tokens or compact in tokens


class DeterministicSemanticEmbedder:
    """Offline embedder that projects synonyms and n-grams into a shared space."""

    name = "deterministic"
    model = DETERMINISTIC_MODEL
    dimensions = EMBEDDING_DIMENSIONS

    async def embed(self, texts: Sequence[str]) -> list[list[float]]:
        return [self.embed_text(text) for text in texts]

    async def aclose(self) -> None:
        return None

    def embed_text(self, text: str) -> list[float]:
        """Embed one document without network access."""
        vector = [0.0] * self.dimensions
        normalized = normalize_for_match(html_to_text(text))
        tokens = tokenize(normalized)
        self._add_concepts(vector, detect_concepts(normalized))
        self._add_lexical_features(vector, tokens, normalized)
        return l2_normalize(vector)

    def _add_concepts(self, vector: list[float], concepts: set[str]) -> None:
        for concept in concepts:
            vector[_CONCEPT_INDEX[concept]] += _CONCEPT_WEIGHT
            for cluster, members in _CLUSTERS.items():
                if concept in members:
                    vector[_CLUSTER_INDEX[cluster]] += _CLUSTER_WEIGHT

    def _add_lexical_features(
        self,
        vector: list[float],
        tokens: list[str],
        normalized: str,
    ) -> None:
        for token in tokens:
            vector[_CONCEPT_DIM + _bucket(token, _LEXICAL_DIM)] += _UNIGRAM_WEIGHT
        for left, right in itertools.pairwise(tokens):
            gram = f"{left}_{right}"
            vector[_CONCEPT_DIM + _bucket(gram, _LEXICAL_DIM)] += _BIGRAM_WEIGHT
        compact = normalized.replace(" ", "")
        char_offset = _CONCEPT_DIM + _LEXICAL_DIM
        for index in range(max(0, len(compact) - 2)):
            gram = compact[index : index + 3]
            vector[char_offset + _bucket(gram, _CHAR_DIM)] += _CHAR_WEIGHT


class OpenAIEmbeddingProvider:
    """Async OpenAI embeddings adapter using httpx."""

    name = "openai"

    def __init__(
        self,
        api_key: str,
        *,
        model: str = OPENAI_EMBEDDING_MODEL,
        dimensions: int = EMBEDDING_DIMENSIONS,
        timeout_seconds: float = 30.0,
        client: httpx.AsyncClient | None = None,
        base_url: str = OPENAI_EMBEDDINGS_URL,
        batch_size: int = 64,
    ) -> None:
        if not api_key:
            raise EmbeddingError("OPENAI_API_KEY is required for OpenAIEmbeddingProvider")
        self._api_key = api_key
        self.model = model
        self.dimensions = dimensions
        self._owns_client = client is None
        self._client = client or httpx.AsyncClient(timeout=httpx.Timeout(timeout_seconds))
        self._base_url = base_url
        self._batch_size = batch_size

    async def embed(self, texts: Sequence[str]) -> list[list[float]]:
        if not texts:
            return []
        vectors: list[list[float]] = []
        for start in range(0, len(texts), self._batch_size):
            batch = list(texts[start : start + self._batch_size])
            vectors.extend(await self._embed_batch(batch))
        return vectors

    async def aclose(self) -> None:
        if self._owns_client:
            await self._client.aclose()

    async def _embed_batch(self, texts: list[str]) -> list[list[float]]:
        payload = {"model": self.model, "input": texts}
        headers = {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
        }
        try:
            response = await self._client.post(self._base_url, headers=headers, json=payload)
        except httpx.HTTPError as exc:
            raise EmbeddingError(f"OpenAI embeddings transport error: {exc}") from exc
        if not response.is_success:
            raise EmbeddingError(
                f"OpenAI embeddings HTTP {response.status_code}: {response.text[:500]}"
            )
        return _vectors_from_openai(
            response.json(),
            expected=len(texts),
            dimensions=self.dimensions,
        )


def _vectors_from_openai(
    payload: dict[str, Any],
    *,
    expected: int,
    dimensions: int,
) -> list[list[float]]:
    rows = payload.get("data")
    if not isinstance(rows, list) or len(rows) != expected:
        raise EmbeddingError("OpenAI embeddings response is missing data rows")
    ordered = sorted(rows, key=lambda row: int(row.get("index", 0)))
    vectors: list[list[float]] = []
    for row in ordered:
        raw = row.get("embedding")
        if not isinstance(raw, list) or len(raw) != dimensions:
            raise EmbeddingError("OpenAI embeddings response has an unexpected dimension")
        values = [float(item) for item in raw]
        vectors.append(l2_normalize(values))
    return vectors
