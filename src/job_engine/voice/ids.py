"""Safe interview session identifiers."""

from __future__ import annotations

import re

from job_engine.voice.errors import VoiceError

SESSION_ID_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")


def validate_session_id(session_id: str) -> str:
    """Return a filesystem-safe session id or raise `VoiceError`."""
    text = session_id.strip()
    if not SESSION_ID_PATTERN.fullmatch(text):
        raise VoiceError("session_id must match ^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
    if ".." in text or "/" in text or "\\" in text:
        raise VoiceError("session_id must not contain path separators or parent segments")
    return text
