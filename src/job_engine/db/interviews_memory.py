"""In-memory interview repository for tests and fixture runs."""

from __future__ import annotations

from job_engine.voice.models import InterviewSession


class InMemoryInterviewRepository:
    """Process-local store keyed by session identifier."""

    def __init__(self) -> None:
        self._sessions: dict[str, InterviewSession] = {}

    async def upsert(self, session: InterviewSession) -> InterviewSession:
        self._sessions[session.session_id] = session
        return session

    async def get(self, session_id: str) -> InterviewSession | None:
        return self._sessions.get(session_id)
