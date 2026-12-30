"""Interview session repository protocol."""

from __future__ import annotations

from typing import Protocol

from job_engine.voice.models import InterviewSession


class InterviewRepository(Protocol):
    """Async persistence API for voice interview sessions."""

    async def upsert(self, session: InterviewSession) -> InterviewSession:
        """Insert or replace a session and its turns."""

    async def get(self, session_id: str) -> InterviewSession | None:
        """Return a session by identifier."""
