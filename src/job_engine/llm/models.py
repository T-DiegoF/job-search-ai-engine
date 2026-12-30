"""Typed Pydantic v2 request and response models for LLM calls."""

from __future__ import annotations

from decimal import Decimal
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from job_engine.llm.errors import LLMErrorType

ChatRole = Literal["system", "user", "assistant"]
ReasoningEffort = Literal["low", "medium", "high"]
StreamChunkType = Literal["text", "usage", "done"]
CallStatus = Literal["success", "error"]


class ChatMessage(BaseModel):
    """Single chat turn sent to a provider."""

    model_config = ConfigDict(extra="forbid")

    role: ChatRole
    content: str


class SamplingConfig(BaseModel):
    """Sampling and reasoning controls applied before dispatch."""

    model_config = ConfigDict(extra="forbid")

    temperature: float | None = Field(default=0.0, ge=0.0, le=2.0)
    top_p: float | None = Field(default=None, ge=0.0, le=1.0)
    max_tokens: int | None = Field(default=1024, ge=1)
    stop: list[str] | None = None
    seed: int | None = None
    reasoning_effort: ReasoningEffort | None = None


class TokenUsage(BaseModel):
    """Normalized token accounting across providers."""

    model_config = ConfigDict(extra="forbid")

    prompt_tokens: int = Field(default=0, ge=0)
    completion_tokens: int = Field(default=0, ge=0)
    cached_tokens: int = Field(default=0, ge=0)
    cache_write_tokens: int = Field(default=0, ge=0)
    reasoning_tokens: int = Field(default=0, ge=0)

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens

    @property
    def uncached_prompt_tokens(self) -> int:
        return max(0, self.prompt_tokens - self.cached_tokens - self.cache_write_tokens)


class LLMRequest(BaseModel):
    """Provider-agnostic completion request."""

    model_config = ConfigDict(extra="forbid")

    model: str
    messages: list[ChatMessage]
    sampling: SamplingConfig = Field(default_factory=SamplingConfig)
    task_name: str = "unspecified"
    request_id: str | None = None
    enable_prompt_cache: bool = False
    is_batch: bool = False

    @field_validator("messages")
    @classmethod
    def require_messages(cls, value: list[ChatMessage]) -> list[ChatMessage]:
        if not value:
            raise ValueError("messages must contain at least one turn")
        return value


class LLMResponse(BaseModel):
    """Normalized completion result returned to callers."""

    model_config = ConfigDict(extra="forbid")

    request_id: str
    provider: str
    model: str
    content: str
    usage: TokenUsage
    finish_reason: str | None = None
    latency_ms: float
    ttft_ms: float | None = None
    estimated_cost_usd: Decimal
    is_streaming: bool = False
    is_batch: bool = False


class StreamChunk(BaseModel):
    """Typed streaming event: text delta, usage snapshot, or terminal marker."""

    model_config = ConfigDict(extra="forbid")

    type: StreamChunkType
    text: str = ""
    usage: TokenUsage | None = None
    ttft_ms: float | None = None
    latency_ms: float | None = None
    finish_reason: str | None = None


class BatchJobRequest(BaseModel):
    """Batch of independent completion requests sharing one task name."""

    model_config = ConfigDict(extra="forbid")

    requests: list[LLMRequest]
    task_name: str = "batch"

    @field_validator("requests")
    @classmethod
    def require_requests(cls, value: list[LLMRequest]) -> list[LLMRequest]:
        if not value:
            raise ValueError("batch must contain at least one request")
        return value


class BatchJobResult(BaseModel):
    """Completed batch with discounted cost accounting."""

    model_config = ConfigDict(extra="forbid")

    job_id: str
    status: Literal["completed", "failed"]
    results: list[LLMResponse]
    total_cost_usd: Decimal
    batch_discount_applied: bool
    errors: list[str] = Field(default_factory=list)


class LLMCallRecord(BaseModel):
    """One telemetry ledger row for a successful or failed LLM call."""

    model_config = ConfigDict(extra="forbid")

    id: str
    request_id: str
    task_name: str
    provider: str
    model: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cached_tokens: int = 0
    reasoning_tokens: int = 0
    estimated_cost_usd: Decimal = Decimal("0")
    latency_ms: float = 0.0
    ttft_ms: float | None = None
    is_streaming: bool = False
    is_batch: bool = False
    status: CallStatus
    error_type: LLMErrorType | None = None
    error_message: str | None = None
    created_at: str | None = None


class TelemetryListFilters(BaseModel):
    """Optional filters for listing recent telemetry records."""

    model_config = ConfigDict(extra="forbid")

    model: str | None = None
    task_name: str | None = None
    status: CallStatus | None = None
    limit: int = Field(default=50, ge=1, le=500)


class TelemetryGroupSummary(BaseModel):
    """Aggregated metrics for one model or task grouping."""

    model_config = ConfigDict(extra="forbid")

    key: str
    call_count: int
    error_count: int
    error_rate: float
    total_prompt_tokens: int
    total_completion_tokens: int
    total_cached_tokens: int
    total_reasoning_tokens: int
    avg_prompt_tokens: float
    avg_completion_tokens: float
    total_cost_usd: Decimal
    avg_cost_usd: Decimal
    cache_hit_savings_usd: Decimal
    p50_latency_ms: float
    p95_latency_ms: float
    avg_ttft_ms: float | None = None


class TelemetrySummary(BaseModel):
    """Ledger-wide summary plus breakdowns by model and task name."""

    model_config = ConfigDict(extra="forbid")

    total_calls: int
    error_rate: float
    total_cost_usd: Decimal
    by_model: list[TelemetryGroupSummary]
    by_task_name: list[TelemetryGroupSummary]
