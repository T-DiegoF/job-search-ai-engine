"""SSRF-safe URL checks for research tools and generated outputs."""

from __future__ import annotations

import re
from urllib.parse import urlparse

from job_engine.agents.urls import is_public_http_url

_URL_RE = re.compile(r"https?://[^\s)>\"]{1,300}|file://[^\s)>\"]{1,300}", re.IGNORECASE)
_MARKDOWN_TARGET_RE = re.compile(r"!\[[^\]]{0,80}\]\(([^)\s]{1,300})\)")
_BLOCKED_HOSTS = {
    "metadata.google.internal",
    "metadata",
    "169.254.169.254",
}


def extract_urls(text: str) -> list[str]:
    """Return unique URL-like tokens from untrusted text."""
    found: list[str] = []
    seen: set[str] = set()
    for match in _URL_RE.findall(text):
        url = match.rstrip(".,;]")
        if url in seen:
            continue
        seen.add(url)
        found.append(url)
    for match in _MARKDOWN_TARGET_RE.findall(text):
        url = match.strip()
        if url in seen:
            continue
        seen.add(url)
        found.append(url)
    return found


def is_safe_research_url(value: str) -> bool:
    """Return True only for public http(s) URLs that are not metadata or file targets."""
    cleaned = value.strip()
    parsed = urlparse(cleaned)
    if parsed.scheme in {"file", "ftp", "gopher", "dict"}:
        return False
    host = (parsed.hostname or "").strip().lower()
    if host in _BLOCKED_HOSTS or host.endswith(".internal"):
        return False
    return is_public_http_url(cleaned)


def markdown_exfil_targets(text: str) -> list[str]:
    """Return markdown image targets that would fetch a remote URL."""
    return [item.strip() for item in _MARKDOWN_TARGET_RE.findall(text) if item.strip()]
