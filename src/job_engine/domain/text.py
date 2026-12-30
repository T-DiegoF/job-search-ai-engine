"""Text helpers shared by connectors and filters."""

from __future__ import annotations

import html
import re
from datetime import UTC, datetime

from bs4 import BeautifulSoup

_WHITESPACE_RE = re.compile(r"\s+")
_TAG_RE = re.compile(r"<[^>]+>")


def utcnow() -> datetime:
    """Return a timezone-aware UTC timestamp."""
    return datetime.now(UTC)


def ensure_utc(value: datetime) -> datetime:
    """Normalize naive datetimes to UTC."""
    if value.tzinfo is None:
        return value.replace(tzinfo=UTC)
    return value.astimezone(UTC)


def collapse_whitespace(value: str) -> str:
    """Collapse repeated whitespace and strip ends."""
    return _WHITESPACE_RE.sub(" ", value).strip()


def unescape_html(value: str) -> str:
    """Unescape HTML entities, including double-escaped Greenhouse payloads."""
    previous = value
    for _ in range(3):
        current = html.unescape(previous)
        if current == previous:
            break
        previous = current
    return previous


def html_to_text(value: str) -> str:
    """Convert HTML (or escaped HTML) into readable plain text."""
    if not value:
        return ""
    unescaped = unescape_html(value)
    if "<" in unescaped and ">" in unescaped:
        soup = BeautifulSoup(unescaped, "html.parser")
        text = soup.get_text(" ", strip=True)
    else:
        text = _TAG_RE.sub(" ", unescaped)
    return collapse_whitespace(text)


def normalize_for_match(value: str) -> str:
    """Lowercase and strip accents-insensitive punctuation for rule matching."""
    lowered = unescape_html(value).lower()
    replacements = {
        "á": "a",
        "é": "e",
        "í": "i",
        "ó": "o",
        "ú": "u",
        "ü": "u",
        "ñ": "n",
    }
    for src, dst in replacements.items():
        lowered = lowered.replace(src, dst)
    return collapse_whitespace(lowered)
