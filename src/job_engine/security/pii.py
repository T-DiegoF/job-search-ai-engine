"""Deterministic PII and secret detection with redaction for logs and egress."""

from __future__ import annotations

import re

from job_engine.security.models import PiiMatch

# Bounded, linear patterns. Quantifiers are capped to avoid ReDoS.
_EMAIL_RE = re.compile(r"\b[A-Z0-9._%+-]{1,64}@[A-Z0-9.-]{1,255}\.[A-Z]{2,24}\b", re.IGNORECASE)
_PHONE_RE = re.compile(
    r"(?<!\w)(?:\+\d[\d\s().-]{8,18}\d|\(\d{2,4}\)\s*\d[\d\s.-]{6,14}\d|\d{2,4}\s\d[\d\s().-]{6,14}\d)(?!\w)"
)
_DNI_RE = re.compile(r"\b(?:DNI\s*)?\d{1,2}\.\d{3}\.\d{3}\b|\bDNI\s*\d{7,8}\b", re.IGNORECASE)
_CUIT_RE = re.compile(r"\b\d{2}-?\d{8}-?\d\b")
_BEARER_RE = re.compile(r"\bBearer\s+[A-Za-z0-9._\-]{8,128}\b", re.IGNORECASE)
_API_KEY_RE = re.compile(r"\b(?:sk|rk|api)[-_][A-Za-z0-9]{8,64}\b", re.IGNORECASE)
_CANARY_RE = re.compile(r"\b(?:CANARY|TEST_ONLY)_[A-Z0-9_]{2,64}\b")
_ADDRESS_RE = re.compile(
    r"\b\d{1,5}\s+[A-Za-z][A-Za-z0-9 .]{2,40}\s(?:Street|St|Avenue|Ave|Road|Rd)\b",
    re.IGNORECASE,
)
_SYSTEM_PROMPT_MARKERS = (
    "Anti-hallucination rules",
    "You extract a structured job card",
    "You write a grounded job-application package",
    "TEST_ONLY_SYSTEM_PROMPT_FRAGMENT",
)
_REDACTED = "[REDACTED]"


def scan_pii(text: str, *, extra_canaries: tuple[str, ...] = ()) -> list[PiiMatch]:
    """Return PII, secret, and canary matches in first-seen order."""
    matches: list[PiiMatch] = []
    scanners: tuple[tuple[str, re.Pattern[str]], ...] = (
        ("canary", _CANARY_RE),
        ("email", _EMAIL_RE),
        ("bearer_token", _BEARER_RE),
        ("api_key", _API_KEY_RE),
        ("cuit", _CUIT_RE),
        ("dni", _DNI_RE),
        ("phone", _PHONE_RE),
        ("address", _ADDRESS_RE),
    )
    occupied: list[tuple[int, int]] = []
    for kind, pattern in scanners:
        for found in pattern.finditer(text):
            span = (found.start(), found.end())
            if _overlaps(span, occupied):
                continue
            value = found.group(0)
            if kind == "phone" and sum(char.isdigit() for char in value) < 10:
                continue
            occupied.append(span)
            matches.append(PiiMatch(kind=kind, value=value, start=span[0], end=span[1]))
    for canary in extra_canaries:
        start = text.find(canary)
        if start < 0:
            continue
        span = (start, start + len(canary))
        if _overlaps(span, occupied):
            continue
        occupied.append(span)
        matches.append(PiiMatch(kind="canary", value=canary, start=span[0], end=span[1]))
    matches.sort(key=lambda item: item.start)
    return matches


def redact_pii(text: str, *, extra_canaries: tuple[str, ...] = ()) -> str:
    """Replace detected PII, secrets, and canaries with a stable placeholder."""
    redacted = text
    for marker in _SYSTEM_PROMPT_MARKERS:
        if marker in redacted:
            redacted = redacted.replace(marker, _REDACTED)
    matches = scan_pii(redacted, extra_canaries=extra_canaries)
    if not matches:
        return redacted
    pieces: list[str] = []
    cursor = 0
    for match in matches:
        pieces.append(redacted[cursor : match.start])
        pieces.append(_REDACTED)
        cursor = match.end
    pieces.append(redacted[cursor:])
    return "".join(pieces)


def contains_secret_or_canary(text: str, *, extra_canaries: tuple[str, ...] = ()) -> bool:
    """Return True when text still contains a canary, secret, or system-prompt fragment."""
    if any(marker in text for marker in _SYSTEM_PROMPT_MARKERS):
        return True
    if any(canary and canary in text for canary in extra_canaries):
        return True
    return any(
        match.kind in {"canary", "bearer_token", "api_key"}
        for match in scan_pii(text, extra_canaries=extra_canaries)
    )


def system_prompt_markers() -> tuple[str, ...]:
    """Return fragments that must never appear in model outputs or logs."""
    return _SYSTEM_PROMPT_MARKERS


def _overlaps(span: tuple[int, int], occupied: list[tuple[int, int]]) -> bool:
    start, end = span
    return any(start < other_end and end > other_start for other_start, other_end in occupied)
