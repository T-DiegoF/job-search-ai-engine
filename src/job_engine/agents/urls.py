"""Public URL and email validation for research tools."""

from __future__ import annotations

import ipaddress
import re
from urllib.parse import urlparse

_EMAIL_RE = re.compile(r"^[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}$", re.IGNORECASE)
_BLOCKED_HOSTS = {"localhost", "localhost.localdomain"}


def normalize_company_name(value: str) -> str:
    """Collapse whitespace and case-fold a company name for fixture lookup."""
    return " ".join(value.split()).casefold()


def is_public_http_url(value: str) -> bool:
    """Return True when value is an http(s) URL with a public hostname."""
    parsed = urlparse(value.strip())
    if parsed.scheme not in {"http", "https"}:
        return False
    if parsed.username or parsed.password:
        return False
    host = (parsed.hostname or "").strip().lower()
    if not host or host in _BLOCKED_HOSTS or host.endswith(".local"):
        return False
    return not _is_private_host(host)


def require_public_http_url(value: str) -> str:
    """Return a stripped public URL or raise ValueError."""
    cleaned = value.strip()
    if not is_public_http_url(cleaned):
        raise ValueError(f"URL is not a public http(s) address: {value}")
    return cleaned


def is_public_email(value: str) -> bool:
    """Return True when value looks like a published email address."""
    return bool(_EMAIL_RE.fullmatch(value.strip()))


def unique_public_urls(values: list[str]) -> list[str]:
    """Keep unique public URLs in first-seen order."""
    seen: set[str] = set()
    cleaned: list[str] = []
    for item in values:
        url = item.strip()
        if not url or url in seen or not is_public_http_url(url):
            continue
        seen.add(url)
        cleaned.append(url)
    return cleaned


def _is_private_host(host: str) -> bool:
    try:
        address = ipaddress.ip_address(host)
    except ValueError:
        return False
    return bool(
        address.is_private
        or address.is_loopback
        or address.is_link_local
        or address.is_reserved
        or address.is_multicast
    )
