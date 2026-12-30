"""Pydantic models for interview plans, turns, sessions, and feedback."""

from __future__ import annotations

from decimal import Decimal
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

HiringSignal = Literal["strong_yes", "yes", "lean_yes", "lean_no", "no"]
SessionStatus = Literal["in_progress", "completed"]
AnswerModality = Literal["text", "audio"]


class InterviewQuestion(BaseModel):
    """One planned interviewer question grounded in the job card and KB."""

    model_config = ConfigDict(extra="forbid")

    question_id: str
    prompt: str
    focus: str
    kb_source_ids: list[str] = Field(default_factory=list)


class InterviewPlan(BaseModel):
    """Multi-turn interview plan built from a real posting and the candidate KB."""

    model_config = ConfigDict(extra="forbid")

    job_posting_id: str
    role_title: str
    company_name: str
    questions: list[InterviewQuestion]


class GroundedSuggestion(BaseModel):
    """Improvement suggestion that cites a candidate knowledge-base fact."""

    model_config = ConfigDict(extra="forbid")

    suggestion: str
    source_id: str


class QuestionScore(BaseModel):
    """Per-question rubric score and concise critique."""

    model_config = ConfigDict(extra="forbid")

    question_id: str
    question: str
    score: int = Field(ge=0, le=100)
    critique: str


class InterviewFeedbackReport(BaseModel):
    """Structured, actionable feedback after a completed simulated interview."""

    model_config = ConfigDict(extra="forbid")

    session_id: str
    job_posting_id: str
    overall_score: int = Field(ge=0, le=100)
    per_question: list[QuestionScore]
    strengths: list[str]
    gaps_to_address: list[str]
    grounded_improvement_suggestions: list[GroundedSuggestion]
    hiring_signal: HiringSignal
    summary: str


class TurnLatency(BaseModel):
    """Per-turn STT, LLM, and TTS latency plus cumulative cost."""

    model_config = ConfigDict(extra="forbid")

    stt_latency_ms: float = Field(default=0.0, ge=0)
    llm_latency_ms: float = Field(default=0.0, ge=0)
    tts_latency_ms: float = Field(default=0.0, ge=0)
    total_turn_latency_ms: float = Field(default=0.0, ge=0)
    audio_duration_ms: float = Field(default=0.0, ge=0)
    turn_cost_usd: Decimal = Decimal("0")
    cumulative_cost_usd: Decimal = Decimal("0")


class BargeInMetadata(BaseModel):
    """Interruption metadata recorded when the candidate barges in."""

    model_config = ConfigDict(extra="forbid")

    interrupted: bool = False
    barge_in_at_ms: float | None = Field(default=None, ge=0)
    tts_truncated: bool = False


class InterviewTurn(BaseModel):
    """One candidate answer and the interviewer response that followed."""

    model_config = ConfigDict(extra="forbid")

    turn_index: int = Field(ge=0)
    question_id: str
    question: str
    candidate_transcript: str
    interviewer_text: str
    modality: AnswerModality
    latency: TurnLatency
    barge_in: BargeInMetadata = Field(default_factory=BargeInMetadata)
    interviewer_audio_wav_base64: str | None = None


class InterviewSession(BaseModel):
    """Persisted interview session state."""

    model_config = ConfigDict(extra="forbid")

    session_id: str
    job_posting_id: str
    status: SessionStatus
    plan: InterviewPlan
    turns: list[InterviewTurn] = Field(default_factory=list)
    current_question_index: int = Field(default=0, ge=0)
    current_question: str
    current_audio_wav_base64: str | None = None
    total_cost_usd: Decimal = Decimal("0")
    feedback: InterviewFeedbackReport | None = None

    @field_validator("session_id")
    @classmethod
    def require_safe_session_id(cls, value: str) -> str:
        from job_engine.voice.ids import validate_session_id

        return validate_session_id(value)


class InterviewStartResult(BaseModel):
    """API/CLI payload returned when a session starts."""

    model_config = ConfigDict(extra="forbid")

    session_id: str
    job_posting_id: str
    question: str
    question_id: str
    audio_wav_base64: str | None = None
    latency: TurnLatency


class InterviewTurnResult(BaseModel):
    """API/CLI payload returned after one candidate turn."""

    model_config = ConfigDict(extra="forbid")

    session_id: str
    status: SessionStatus
    interviewer_text: str
    next_question_id: str | None = None
    audio_wav_base64: str | None = None
    transcript: str
    latency: TurnLatency
    barge_in: BargeInMetadata
    done: bool = False


class STTResult(BaseModel):
    """Speech-to-text transcript with duration, latency, and cost."""

    model_config = ConfigDict(extra="forbid")

    transcript: str
    duration_ms: float = Field(ge=0)
    latency_ms: float = Field(ge=0)
    estimated_cost_usd: Decimal
    provider: str
    model: str


class TTSResult(BaseModel):
    """Text-to-speech WAV bytes with duration, latency, and cost."""

    model_config = ConfigDict(extra="forbid")

    wav_bytes: bytes
    duration_ms: float = Field(ge=0)
    latency_ms: float = Field(ge=0)
    estimated_cost_usd: Decimal
    provider: str
    model: str
    truncated: bool = False
