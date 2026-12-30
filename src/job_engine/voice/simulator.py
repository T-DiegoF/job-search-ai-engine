"""Multi-turn voice interview simulator with latency, barge-in, and rubric feedback."""

from __future__ import annotations

import base64
import time
from decimal import Decimal
from uuid import uuid4

from job_engine.db.cards import JobCardRepository
from job_engine.db.interviews import InterviewRepository
from job_engine.db.repository import JobRepository
from job_engine.domain.models import JobPosting
from job_engine.extract.parser import parse_json_object
from job_engine.llm.client import InstrumentedLLMClient
from job_engine.llm.models import ChatMessage, LLMRequest, SamplingConfig
from job_engine.prompts.interview import FEEDBACK_TASK, TURN_TASK
from job_engine.rag.kb import load_experience_kb
from job_engine.rag.models import ExperienceKnowledgeBase
from job_engine.voice.audio import synthesize_wav
from job_engine.voice.errors import InterviewConflictError, InterviewNotFoundError
from job_engine.voice.ids import validate_session_id
from job_engine.voice.models import (
    BargeInMetadata,
    InterviewFeedbackReport,
    InterviewSession,
    InterviewStartResult,
    InterviewTurn,
    InterviewTurnResult,
    TurnLatency,
)
from job_engine.voice.planner import build_interview_plan
from job_engine.voice.protocol import STTProvider, TTSProvider


class InterviewSimulator:
    """Run a job-specific interview with text or WAV answers."""

    def __init__(
        self,
        *,
        jobs: JobRepository,
        cards: JobCardRepository,
        sessions: InterviewRepository,
        llm_client: InstrumentedLLMClient,
        stt: STTProvider,
        tts: TTSProvider,
        knowledge_base: ExperienceKnowledgeBase | None = None,
        model: str = "mock-economy",
    ) -> None:
        self._jobs = jobs
        self._cards = cards
        self._sessions = sessions
        self._llm = llm_client
        self._stt = stt
        self._tts = tts
        self._kb = knowledge_base or load_experience_kb()
        self._model = model

    async def start(
        self,
        job_id: str,
        *,
        include_audio: bool = True,
    ) -> InterviewStartResult:
        """Create a session, persist it, and speak the first question."""
        job = await self._require_job(job_id)
        card = await self._cards.get(job_id)
        plan = build_interview_plan(job, card, self._kb)
        first = plan.questions[0]
        tts_started = time.perf_counter()
        audio_b64: str | None = None
        tts_latency = 0.0
        tts_cost = Decimal("0")
        duration_ms = 0.0
        if include_audio:
            spoken = await self._tts.synthesize(first.prompt)
            audio_b64 = base64.b64encode(spoken.wav_bytes).decode("ascii")
            tts_latency = spoken.latency_ms
            tts_cost = spoken.estimated_cost_usd
            duration_ms = spoken.duration_ms
        else:
            tts_latency = (time.perf_counter() - tts_started) * 1000
        session_id = validate_session_id(f"iv{uuid4().hex[:16]}")
        latency = TurnLatency(
            tts_latency_ms=tts_latency,
            total_turn_latency_ms=tts_latency,
            audio_duration_ms=duration_ms,
            turn_cost_usd=tts_cost,
            cumulative_cost_usd=tts_cost,
        )
        session = InterviewSession(
            session_id=session_id,
            job_posting_id=job_id,
            status="in_progress",
            plan=plan,
            current_question_index=0,
            current_question=first.prompt,
            current_audio_wav_base64=audio_b64,
            total_cost_usd=tts_cost,
        )
        await self._sessions.upsert(session)
        return InterviewStartResult(
            session_id=session_id,
            job_posting_id=job_id,
            question=first.prompt,
            question_id=first.question_id,
            audio_wav_base64=audio_b64,
            latency=latency,
        )

    async def submit_turn(
        self,
        session_id: str,
        *,
        transcript: str | None = None,
        audio_wav: bytes | None = None,
        interrupted: bool = False,
        barge_in_at_ms: float | None = None,
        include_audio: bool = True,
    ) -> InterviewTurnResult:
        """Accept a text or WAV answer and return the next interviewer utterance."""
        session = await self._require_session(session_id)
        if session.status != "in_progress":
            raise InterviewConflictError("interview session is already completed")
        if session.current_question_index >= len(session.plan.questions):
            raise InterviewConflictError("all planned questions have already been answered")
        turn_started = time.perf_counter()
        stt_latency = 0.0
        stt_cost = Decimal("0")
        duration_ms = 0.0
        modality: str = "text"
        answer = (transcript or "").strip()
        if audio_wav is not None:
            modality = "audio"
            stt = await self._stt.transcribe(audio_wav)
            answer = stt.transcript
            stt_latency = stt.latency_ms
            stt_cost = stt.estimated_cost_usd
            duration_ms = stt.duration_ms
        if not answer:
            raise InterviewConflictError("candidate answer must include transcript or WAV audio")
        question = session.plan.questions[session.current_question_index]
        next_index = session.current_question_index + 1
        next_question = (
            session.plan.questions[next_index] if next_index < len(session.plan.questions) else None
        )
        llm_started = time.perf_counter()
        interviewer_text, llm_cost = await self._next_utterance(
            session,
            question.prompt,
            answer,
            next_question.prompt if next_question is not None else "",
        )
        llm_latency = (time.perf_counter() - llm_started) * 1000
        tts_latency = 0.0
        tts_cost = Decimal("0")
        audio_b64: str | None = None
        truncated = False
        if include_audio:
            spoken = await self._tts.synthesize(interviewer_text, interrupted=interrupted)
            audio_b64 = base64.b64encode(spoken.wav_bytes).decode("ascii")
            tts_latency = spoken.latency_ms
            tts_cost = spoken.estimated_cost_usd
            duration_ms = duration_ms or spoken.duration_ms
            truncated = spoken.truncated
        turn_cost = stt_cost + llm_cost + tts_cost
        cumulative = session.total_cost_usd + turn_cost
        total_latency = (time.perf_counter() - turn_started) * 1000
        latency = TurnLatency(
            stt_latency_ms=stt_latency,
            llm_latency_ms=llm_latency,
            tts_latency_ms=tts_latency,
            total_turn_latency_ms=total_latency,
            audio_duration_ms=duration_ms,
            turn_cost_usd=turn_cost,
            cumulative_cost_usd=cumulative,
        )
        barge = BargeInMetadata(
            interrupted=interrupted,
            barge_in_at_ms=barge_in_at_ms,
            tts_truncated=truncated,
        )
        turn = InterviewTurn(
            turn_index=len(session.turns),
            question_id=question.question_id,
            question=question.prompt,
            candidate_transcript=answer,
            interviewer_text=interviewer_text,
            modality="audio" if modality == "audio" else "text",
            latency=latency,
            barge_in=barge,
            interviewer_audio_wav_base64=audio_b64,
        )
        done = next_question is None
        updated = session.model_copy(
            update={
                "turns": [*session.turns, turn],
                "current_question_index": next_index,
                "current_question": next_question.prompt if next_question is not None else "",
                "current_audio_wav_base64": audio_b64,
                "total_cost_usd": cumulative,
            }
        )
        await self._sessions.upsert(updated)
        return InterviewTurnResult(
            session_id=session.session_id,
            status=updated.status,
            interviewer_text=interviewer_text,
            next_question_id=None if next_question is None else next_question.question_id,
            audio_wav_base64=audio_b64,
            transcript=answer,
            latency=latency,
            barge_in=barge,
            done=done,
        )

    async def finish(self, session_id: str) -> InterviewFeedbackReport:
        """Generate, persist, and return structured rubric feedback."""
        session = await self._require_session(session_id)
        if not session.turns:
            raise InterviewConflictError("finish requires at least one answered turn")
        if session.feedback is not None:
            return session.feedback
        payload = _feedback_payload(session, self._kb)
        response = await self._llm.complete(
            LLMRequest(
                model=self._model,
                messages=[
                    ChatMessage(
                        role="system",
                        content="Return structured interview feedback as JSON.",
                    ),
                    ChatMessage(role="user", content=payload),
                ],
                sampling=SamplingConfig(temperature=0.0, max_tokens=1024),
                task_name=FEEDBACK_TASK,
            )
        )
        report = InterviewFeedbackReport.model_validate(parse_json_object(response.content))
        updated = session.model_copy(
            update={
                "status": "completed",
                "feedback": report,
                "total_cost_usd": session.total_cost_usd + response.estimated_cost_usd,
            }
        )
        await self._sessions.upsert(updated)
        return report

    async def get_session(self, session_id: str) -> InterviewSession:
        """Return persisted session state."""
        return await self._require_session(session_id)

    async def _next_utterance(
        self,
        session: InterviewSession,
        question: str,
        answer: str,
        next_question: str,
    ) -> tuple[str, Decimal]:
        payload = (
            f"SESSION_ID: {session.session_id}\n"
            f"JOB_POSTING_ID: {session.job_posting_id}\n"
            f"QUESTION: {question}\n"
            f"ANSWER: {answer}\n"
            f"NEXT_QUESTION: {next_question}\n"
        )
        response = await self._llm.complete(
            LLMRequest(
                model=self._model,
                messages=[
                    ChatMessage(role="system", content="You are a technical interviewer."),
                    ChatMessage(role="user", content=payload),
                ],
                sampling=SamplingConfig(temperature=0.0, max_tokens=256),
                task_name=TURN_TASK,
            )
        )
        text = response.content.strip() or next_question or "Thanks. We can wrap up."
        return text, response.estimated_cost_usd

    async def _require_job(self, job_id: str) -> JobPosting:
        job = await self._jobs.get_by_public_id(job_id)
        if job is None:
            raise InterviewNotFoundError(f"job posting not found: {job_id}")
        return job

    async def _require_session(self, session_id: str) -> InterviewSession:
        safe_id = validate_session_id(session_id)
        session = await self._sessions.get(safe_id)
        if session is None:
            raise InterviewNotFoundError(f"interview session not found: {safe_id}")
        return session


def encode_candidate_wav(transcript: str) -> bytes:
    """Build a mock candidate WAV that MockSTTProvider can transcribe."""
    return synthesize_wav(transcript)


def _feedback_payload(session: InterviewSession, knowledge_base: ExperienceKnowledgeBase) -> str:
    lines = [
        f"SESSION_ID: {session.session_id}",
        f"JOB_POSTING_ID: {session.job_posting_id}",
        f"ROLE: {session.plan.role_title}",
        f"COMPANY: {session.plan.company_name}",
    ]
    for turn in session.turns:
        lines.extend(
            [
                f"QUESTION_ID: {turn.question_id}",
                f"QUESTION: {turn.question}",
                f"ANSWER: {turn.candidate_transcript}",
            ]
        )
    for entry in knowledge_base.entries:
        lines.append(f"SOURCE_ID: {entry.source_id}")
        summary = entry.sections.get("summary") or entry.title
        lines.append(f"FACT: {summary}")
    return "\n".join(lines)
