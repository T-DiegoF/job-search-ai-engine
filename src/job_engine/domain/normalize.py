"""Deterministic inference of English, remote policy, and company size."""

from __future__ import annotations

import re

from job_engine.domain.models import EnglishRequirement, RemotePolicy
from job_engine.domain.text import html_to_text, normalize_for_match

_ENGLISH_TOKEN = r"(?:english|ingles)"
_DESIRABLE = r"(?:plus|nice to have|preferred|desirable|deseable|preferible|a plus)"

_FLUENT_PATTERNS = [
    (
        rf"{_ENGLISH_TOKEN}.{{0,48}}"
        r"(?:fluent|fluido|native|nativo|c2|bilingual|bilingue|mother tongue)"
    ),
    rf"(?:fluent|fluido|native|nativo|c2|bilingual|bilingue).{{0,48}}{_ENGLISH_TOKEN}",
    r"\bc2\b",
]
_ADVANCED_PATTERNS = [
    rf"{_ENGLISH_TOKEN}.{{0,48}}(?:advanced|avanzado|c1|proficient|full professional)",
    rf"(?:advanced|avanzado|c1|proficient|full professional).{{0,48}}{_ENGLISH_TOKEN}",
    r"\bc1\b",
]
_UPPER_PATTERNS = [
    rf"{_ENGLISH_TOKEN}.{{0,48}}(?:b2\+?|upper[- ]intermediate|upper intermediate)",
    rf"(?:b2\+?|upper[- ]intermediate).{{0,48}}{_ENGLISH_TOKEN}",
    r"\bb2\+\b",
    r"upper[- ]intermediate english",
    r"ingles upper[- ]intermediate",
]
_INTERMEDIATE_PATTERNS = [
    rf"{_ENGLISH_TOKEN}.{{0,48}}(?:intermediate|intermedio|b1)",
    rf"(?:intermediate|intermedio|b1).{{0,48}}{_ENGLISH_TOKEN}",
]
_BASIC_PATTERNS = [
    (
        rf"{_ENGLISH_TOKEN}.{{0,48}}"
        r"(?:basic|basico|a2|a1|technical reading|lectura tecnica|"
        r"reading comprehension|comprension lectora)"
    ),
    (
        r"(?:basic|basico|technical reading|lectura tecnica|reading comprehension)"
        rf".{{0,48}}{_ENGLISH_TOKEN}"
    ),
    r"lectura tecnica",
    r"technical reading",
]
_MENTION_PATTERNS = [
    rf"\b{_ENGLISH_TOKEN}\b",
]
_DESIRABLE_PATTERNS = [
    rf"{_ENGLISH_TOKEN}.{{0,32}}{_DESIRABLE}",
    rf"{_DESIRABLE}.{{0,32}}{_ENGLISH_TOKEN}",
]

_HYBRID_RE = re.compile(r"\b(hybrid|hibrido|hibrida)\b")
_ONSITE_RE = re.compile(
    r"\b(on[- ]?site|onsite|presencial|in[- ]office|in office|office[- ]based)\b"
)
_REMOTE_RE = re.compile(
    r"\b(remote|remoto|work from home|wfh|teletrabajo|100\s*%?\s*remote|fully remote)\b"
)

_SIZE_RANGE_RE = re.compile(
    r"(\d{1,6})\s*[-a]\s*(\d{1,6})\s*(?:employees|employee|empleados|people|personas)"
)
_SIZE_MAX_RE = re.compile(
    r"(?:up to|hasta|max(?:imum)?|company size[:\s]+)\s*(\d{1,6})\s*(?:employees|empleados)?"
)
_SIZE_PLUS_RE = re.compile(r"(\d{1,6})\+\s*(?:employees|empleados)")
_SIZE_EXACT_RE = re.compile(
    r"(?:team of|empresa de|company of|somos|we are)?\s*"
    r"(\d{1,6})\s*(?:employees|employee|empleados)"
)


def _matches_any(text: str, patterns: list[str]) -> bool:
    return any(re.search(pattern, text) for pattern in patterns)


def infer_english_requirement(text: str) -> EnglishRequirement:
    """Infer the English requirement from posting text in English or Spanish."""
    normalized = normalize_for_match(html_to_text(text) if "<" in text else text)
    if not normalized:
        return EnglishRequirement.NONE

    desirable_only = _matches_any(normalized, _DESIRABLE_PATTERNS) and not re.search(
        rf"{_ENGLISH_TOKEN}.{{0,40}}(?:required|requerido|mandatory|excluyente|must)",
        normalized,
    )

    if _matches_any(normalized, _FLUENT_PATTERNS):
        return EnglishRequirement.FLUENT
    if _matches_any(normalized, _ADVANCED_PATTERNS):
        return EnglishRequirement.ADVANCED
    if _matches_any(normalized, _UPPER_PATTERNS):
        return EnglishRequirement.UPPER_INTERMEDIATE
    if _matches_any(normalized, _INTERMEDIATE_PATTERNS):
        return EnglishRequirement.INTERMEDIATE
    if _matches_any(normalized, _BASIC_PATTERNS):
        return EnglishRequirement.BASIC
    if desirable_only:
        return EnglishRequirement.NONE
    if _matches_any(normalized, _MENTION_PATTERNS):
        return EnglishRequirement.UNKNOWN
    return EnglishRequirement.NONE


def infer_remote_policy(
    *,
    location: str | None,
    workplace_type: str | None,
    description: str,
) -> RemotePolicy:
    """Infer workplace policy, preferring explicit ATS workplace fields."""
    workplace = normalize_for_match(workplace_type or "")
    if workplace in {"remote", "remoto"}:
        return RemotePolicy.REMOTE
    if workplace in {"hybrid", "hibrido"}:
        return RemotePolicy.HYBRID
    if workplace in {"onsite", "on-site", "on_site", "presencial"}:
        return RemotePolicy.ONSITE

    location_text = normalize_for_match(location or "")
    description_text = normalize_for_match(html_to_text(description))
    blob = f"{location_text} {description_text}".strip()

    if _HYBRID_RE.search(location_text) or (
        _HYBRID_RE.search(blob) and not _REMOTE_RE.search(location_text)
    ):
        return RemotePolicy.HYBRID
    if _ONSITE_RE.search(location_text) or (
        _ONSITE_RE.search(blob) and not _REMOTE_RE.search(blob)
    ):
        return RemotePolicy.ONSITE
    if _REMOTE_RE.search(location_text) or _REMOTE_RE.search(blob):
        return RemotePolicy.REMOTE
    return RemotePolicy.UNKNOWN


def infer_company_size_max(text: str, explicit: int | None = None) -> int | None:
    """Return a known company-size upper bound when the posting states one."""
    if explicit is not None:
        return explicit
    normalized = normalize_for_match(html_to_text(text) if "<" in text else text)
    range_match = _SIZE_RANGE_RE.search(normalized)
    if range_match:
        return int(range_match.group(2))
    plus_match = _SIZE_PLUS_RE.search(normalized)
    if plus_match:
        return int(plus_match.group(1)) + 1
    max_match = _SIZE_MAX_RE.search(normalized)
    if max_match:
        return int(max_match.group(1))
    exact_match = _SIZE_EXACT_RE.search(normalized)
    if exact_match:
        return int(exact_match.group(1))
    return None
