"""Typed workflow state, checkpoints, queue tasks, and API payloads."""

from __future__ import annotations

from datetime import datetime
from decimal import Decimal
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from job_engine.orchestration.paths import validate_run_id

WorkflowStatus = Literal["running", "awaiting_approval", "completed", "failed"]
CheckpointStatus = Literal["succeeded", "failed"]
TaskStatus = Literal["pending", "running", "succeeded", "failed"]
HumanApproval = Literal["approved", "rejected"]
IngestMode = Literal["fixture", "live"]

NODE_INGEST = "ingest"
NODE_HARD_FILTER = "hard_filter"
NODE_EXTRACT_CARDS = "extract_cards"
NODE_RANK_AND_DEDUP = "rank_and_dedup"
NODE_RESEARCH = "research_subagent"
NODE_APPLICATION = "application_subagent"
NODE_APPROVAL = "human_approval_gate"
NODE_FINALIZE = "finalize"
GRAPH_END = "__end__"

DAILY_NODES: tuple[str, ...] = (
    NODE_INGEST,
    NODE_HARD_FILTER,
    NODE_EXTRACT_CARDS,
    NODE_RANK_AND_DEDUP,
    NODE_RESEARCH,
    NODE_APPLICATION,
    NODE_APPROVAL,
    NODE_FINALIZE,
)


def item_step_key(node: str, item_id: str) -> str:
    """Build the per-item idempotency key stored as `(run_id, step_key)`."""
    return f"{node}:{item_id}"


class DailyWorkflowState(BaseModel):
    """Durable state for one daily job-search run."""

    model_config = ConfigDict(extra="forbid")

    run_id: str
    status: WorkflowStatus = "running"
    current_node: str = NODE_INGEST
    completed_steps: set[str] = Field(default_factory=set)
    ingested_job_ids: list[str] = Field(default_factory=list)
    filtered_job_ids: list[str] = Field(default_factory=list)
    extracted_card_ids: list[str] = Field(default_factory=list)
    ranked_job_ids: list[str] = Field(default_factory=list)
    researched_companies: list[str] = Field(default_factory=list)
    application_ids: list[str] = Field(default_factory=list)
    approvals: dict[str, str] = Field(default_factory=dict)
    step_attempts: dict[str, int] = Field(default_factory=dict)
    llm_call_count: int = Field(default=0, ge=0)
    total_cost_usd: Decimal = Decimal("0")
    error: str | None = None
    mode: IngestMode = "fixture"
    top_k: int = Field(default=5, ge=1, le=50)
    summary: dict[str, Any] = Field(default_factory=dict)
    updated_at: datetime | None = None

    @field_validator("run_id")
    @classmethod
    def require_run_id(cls, value: str) -> str:
        return validate_run_id(value)

    @field_validator("completed_steps", mode="before")
    @classmethod
    def coerce_completed_steps(cls, value: object) -> object:
        if value is None:
            return set()
        if isinstance(value, (list, tuple)):
            return {str(item) for item in value}
        return value

    def mark_completed(self, step_key: str) -> None:
        """Record a succeeded node or per-item step."""
        self.completed_steps.add(step_key)


class StepCheckpoint(BaseModel):
    """One persisted node or per-item result keyed by `(run_id, step_key)`."""

    model_config = ConfigDict(extra="forbid")

    run_id: str
    step_key: str
    status: CheckpointStatus

    @field_validator("run_id")
    @classmethod
    def require_checkpoint_run_id(cls, value: str) -> str:
        return validate_run_id(value)

    output: dict[str, Any] = Field(default_factory=dict)
    attempts: int = Field(default=1, ge=0)
    cost_usd: Decimal = Decimal("0")
    error: str | None = None
    updated_at: datetime | None = None


class QueuedTask(BaseModel):
    """One dispatchable workflow node execution."""

    model_config = ConfigDict(extra="forbid")

    task_id: str
    run_id: str
    node: str

    @field_validator("run_id")
    @classmethod
    def require_task_run_id(cls, value: str) -> str:
        return validate_run_id(value)

    payload: dict[str, Any] = Field(default_factory=dict)
    status: TaskStatus = "pending"
    attempts: int = Field(default=0, ge=0)


class CrashPlan(BaseModel):
    """Deterministic interrupt used by tests and the CLI demo."""

    model_config = ConfigDict(extra="forbid")

    after_node: str | None = None
    after_research_items: int | None = Field(default=None, ge=1)
    after_extract_items: int | None = Field(default=None, ge=1)


class DailyWorkflowStartRequest(BaseModel):
    """Start or idempotently fetch a daily workflow run."""

    model_config = ConfigDict(extra="forbid")

    run_id: str | None = None
    mode: IngestMode = "fixture"
    top_k: int = Field(default=5, ge=1, le=50)

    @field_validator("run_id")
    @classmethod
    def require_optional_run_id(cls, value: str | None) -> str | None:
        if value is None:
            return None
        return validate_run_id(value)


class DailyWorkflowResumeRequest(BaseModel):
    """Resume a crashed or paused run after optional human decisions."""

    model_config = ConfigDict(extra="forbid")

    approvals: dict[str, HumanApproval] = Field(default_factory=dict)


class WorkflowCheckpointView(BaseModel):
    """API view of one completed checkpoint."""

    model_config = ConfigDict(extra="forbid")

    step_key: str
    status: CheckpointStatus
    attempts: int
    cost_usd: Decimal
    output: dict[str, Any] = Field(default_factory=dict)


class DailyWorkflowResponse(BaseModel):
    """Current run state, checkpoints, pending approvals, and LLM spend."""

    model_config = ConfigDict(extra="forbid")

    run_id: str
    status: WorkflowStatus
    current_node: str
    completed_steps: list[str]
    ingested_job_ids: list[str]
    filtered_job_ids: list[str]
    extracted_card_ids: list[str]
    ranked_job_ids: list[str]
    researched_companies: list[str]
    application_ids: list[str]
    approvals: dict[str, str]
    pending_approval_ids: list[str]
    step_attempts: dict[str, int]
    total_cost_usd: Decimal
    llm_call_count: int
    error: str | None = None
    summary: dict[str, Any] = Field(default_factory=dict)
    checkpoints: list[WorkflowCheckpointView] = Field(default_factory=list)
    sent: bool = False
