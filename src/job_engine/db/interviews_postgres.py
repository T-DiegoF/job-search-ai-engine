"""Postgres repository for interview sessions and turns."""

from __future__ import annotations

import json

import asyncpg

from job_engine.voice.models import InterviewSession

_UPSERT_SESSION_SQL = """
INSERT INTO interview_sessions (
    session_id, job_posting_id, status, payload, total_cost_usd, updated_at
) VALUES ($1, $2, $3, $4::jsonb, $5, now())
ON CONFLICT (session_id) DO UPDATE SET
    job_posting_id = EXCLUDED.job_posting_id,
    status = EXCLUDED.status,
    payload = EXCLUDED.payload,
    total_cost_usd = EXCLUDED.total_cost_usd,
    updated_at = now()
"""

_UPSERT_TURN_SQL = """
INSERT INTO interview_turns (
    session_id, turn_index, question_id, candidate_transcript, interviewer_text,
    modality, stt_latency_ms, llm_latency_ms, tts_latency_ms, total_turn_latency_ms,
    barge_in, cost_usd, payload
) VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10, $11, $12, $13::jsonb)
ON CONFLICT (session_id, turn_index) DO UPDATE SET
    question_id = EXCLUDED.question_id,
    candidate_transcript = EXCLUDED.candidate_transcript,
    interviewer_text = EXCLUDED.interviewer_text,
    modality = EXCLUDED.modality,
    stt_latency_ms = EXCLUDED.stt_latency_ms,
    llm_latency_ms = EXCLUDED.llm_latency_ms,
    tts_latency_ms = EXCLUDED.tts_latency_ms,
    total_turn_latency_ms = EXCLUDED.total_turn_latency_ms,
    barge_in = EXCLUDED.barge_in,
    cost_usd = EXCLUDED.cost_usd,
    payload = EXCLUDED.payload
"""


class PostgresInterviewRepository:
    """Postgres-backed interview sessions."""

    def __init__(self, pool: asyncpg.Pool) -> None:
        self._pool = pool

    async def upsert(self, session: InterviewSession) -> InterviewSession:
        payload = session.model_dump(mode="json")
        async with self._pool.acquire() as connection, connection.transaction():
            await connection.execute(
                _UPSERT_SESSION_SQL,
                session.session_id,
                session.job_posting_id,
                session.status,
                json.dumps(payload),
                session.total_cost_usd,
            )
            for turn in session.turns:
                turn_payload = turn.model_dump(mode="json")
                await connection.execute(
                    _UPSERT_TURN_SQL,
                    session.session_id,
                    turn.turn_index,
                    turn.question_id,
                    turn.candidate_transcript,
                    turn.interviewer_text,
                    turn.modality,
                    turn.latency.stt_latency_ms,
                    turn.latency.llm_latency_ms,
                    turn.latency.tts_latency_ms,
                    turn.latency.total_turn_latency_ms,
                    turn.barge_in.interrupted,
                    turn.latency.turn_cost_usd,
                    json.dumps(turn_payload),
                )
        return session

    async def get(self, session_id: str) -> InterviewSession | None:
        async with self._pool.acquire() as connection:
            row = await connection.fetchrow(
                "SELECT payload FROM interview_sessions WHERE session_id = $1",
                session_id,
            )
        if row is None:
            return None
        payload = row["payload"]
        if isinstance(payload, str):
            payload = json.loads(payload)
        return InterviewSession.model_validate(payload)
