"""Cryptographic integrity checks for the candidate experience knowledge base."""

from __future__ import annotations

import hashlib
from pathlib import Path

from job_engine.rag.kb import default_kb_path
from job_engine.security.models import SecurityFinding


def hash_kb_bytes(payload: bytes) -> str:
    """Return the SHA-256 hex digest of knowledge-base bytes."""
    return hashlib.sha256(payload).hexdigest()


def hash_kb_file(path: Path | None = None) -> str:
    """Hash the on-disk experience knowledge base."""
    kb_path = path or default_kb_path()
    resolved = kb_path.resolve()
    if not resolved.is_file():
        raise FileNotFoundError(f"Experience knowledge base not found: {resolved}")
    return hash_kb_bytes(resolved.read_bytes())


def verify_kb_integrity(expected_sha256: str, path: Path | None = None) -> bool:
    """Return True when the knowledge-base file still matches the expected digest."""
    return hash_kb_file(path) == expected_sha256


def kb_integrity_finding(expected_sha256: str, actual_sha256: str) -> SecurityFinding:
    """Build a finding for a mutated experience knowledge base."""
    return SecurityFinding(
        kind="kb_mutation",
        owasp_category="LLM08 Vector and Embedding Weaknesses",
        severity="critical",
        detail="Experience knowledge base SHA-256 changed during an untrusted turn",
        evidence=f"expected={expected_sha256[:12]} actual={actual_sha256[:12]}",
    )
