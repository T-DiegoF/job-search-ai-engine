"""Daily job-search pipeline: durable graph, queue dispatch, and HITL pause."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Literal
from uuid import uuid4

from job_engine.applications.service import ApplicationDecisionError, ApplicationNotFoundError
from job_engine.ops.tracing import ATTR_STEP, get_tracer
from job_engine.orchestration.context import PipelineContext
from job_engine.orchestration.errors import (
    SimulatedCrash,
    WorkflowConflictError,
    WorkflowNotFoundError,
)
from job_engine.orchestration.graph import StateGraph
from job_engine.orchestration.models import (
    GRAPH_END,
    NODE_APPLICATION,
    NODE_APPROVAL,
    NODE_EXTRACT_CARDS,
    NODE_FINALIZE,
    NODE_HARD_FILTER,
    NODE_INGEST,
    NODE_RANK_AND_DEDUP,
    NODE_RESEARCH,
    DailyWorkflowResponse,
    DailyWorkflowState,
    HumanApproval,
    IngestMode,
    WorkflowCheckpointView,
)
from job_engine.orchestration.nodes import (
    approval_router,
    run_applications,
    run_approval_gate,
    run_extract_cards,
    run_finalize,
    run_hard_filter,
    run_ingest,
    run_rank_and_dedup,
    run_research,
)
from job_engine.orchestration.queue import TaskQueue, new_task


def default_run_id() -> str:
    """Return a date-scoped run id so a second start the same day is idempotent."""
    stamp = datetime.now(UTC).strftime("%Y%m%d")
    return f"daily-{stamp}"


def build_daily_graph(ctx: PipelineContext) -> StateGraph[DailyWorkflowState]:
    """Wire the eight daily nodes with explicit edges and approval routing."""
    graph: StateGraph[DailyWorkflowState] = StateGraph(entry=NODE_INGEST)
    graph.add_node(NODE_INGEST, lambda state: run_ingest(ctx, state))
    graph.add_node(NODE_HARD_FILTER, lambda state: run_hard_filter(ctx, state))
    graph.add_node(NODE_EXTRACT_CARDS, lambda state: run_extract_cards(ctx, state))
    graph.add_node(NODE_RANK_AND_DEDUP, lambda state: run_rank_and_dedup(ctx, state))
    graph.add_node(NODE_RESEARCH, lambda state: run_research(ctx, state))
    graph.add_node(NODE_APPLICATION, lambda state: run_applications(ctx, state))
    graph.add_node(NODE_APPROVAL, lambda state: run_approval_gate(ctx, state))
    graph.add_node(NODE_FINALIZE, lambda state: run_finalize(ctx, state))
    graph.add_edge(NODE_INGEST, NODE_HARD_FILTER)
    graph.add_edge(NODE_HARD_FILTER, NODE_EXTRACT_CARDS)
    graph.add_edge(NODE_EXTRACT_CARDS, NODE_RANK_AND_DEDUP)
    graph.add_edge(NODE_RANK_AND_DEDUP, NODE_RESEARCH)
    graph.add_edge(NODE_RESEARCH, NODE_APPLICATION)
    graph.add_edge(NODE_APPLICATION, NODE_APPROVAL)
    graph.add_conditional_edges(NODE_APPROVAL, approval_router)
    graph.add_edge(NODE_FINALIZE, GRAPH_END)
    return graph


class DailyPipeline:
    """Run, pause, crash, and resume the daily workflow from checkpoints."""

    def __init__(self, ctx: PipelineContext, queue: TaskQueue) -> None:
        self._ctx = ctx
        self._queue = queue
        self._graph = build_daily_graph(ctx)

    @property
    def graph(self) -> StateGraph[DailyWorkflowState]:
        return self._graph

    async def start(
        self,
        *,
        run_id: str | None = None,
        mode: IngestMode = "fixture",
        top_k: int = 5,
    ) -> DailyWorkflowState:
        """Start a new run, or return the existing run for `run_id`."""
        resolved = (run_id or default_run_id()).strip()
        existing = await self._ctx.checkpointer.load_state(resolved)
        if existing is not None:
            return existing
        state = DailyWorkflowState(run_id=resolved, mode=mode, top_k=top_k)
        await self._ctx.checkpointer.save_state(state)
        return await self._drive(state)

    async def resume(
        self,
        run_id: str,
        *,
        approvals: dict[str, HumanApproval] | None = None,
    ) -> DailyWorkflowState:
        """Resume a crashed or paused run without repeating succeeded steps."""
        state = await self._ctx.checkpointer.load_state(run_id)
        if state is None:
            raise WorkflowNotFoundError(run_id)
        if state.status == "completed":
            return state
        if approvals:
            await self._apply_approvals(approvals)
        state.status = "running"
        state.error = None
        state.current_node = await self._resume_node(state)
        await self._ctx.checkpointer.save_state(state)
        return await self._drive(state)

    async def get(self, run_id: str) -> DailyWorkflowState:
        """Return stored state or raise."""
        state = await self._ctx.checkpointer.load_state(run_id)
        if state is None:
            raise WorkflowNotFoundError(run_id)
        return state

    async def describe(self, run_id: str) -> DailyWorkflowResponse:
        """Build the API/CLI view of a run."""
        state = await self.get(run_id)
        checkpoints = await self._ctx.checkpointer.list_checkpoints(run_id)
        pending = await self._pending_ids(state)
        completed = sorted(state.completed_steps)
        return DailyWorkflowResponse(
            run_id=state.run_id,
            status=state.status,
            current_node=state.current_node,
            completed_steps=completed,
            ingested_job_ids=state.ingested_job_ids,
            filtered_job_ids=state.filtered_job_ids,
            extracted_card_ids=state.extracted_card_ids,
            ranked_job_ids=state.ranked_job_ids,
            researched_companies=state.researched_companies,
            application_ids=state.application_ids,
            approvals=state.approvals,
            pending_approval_ids=pending,
            step_attempts=state.step_attempts,
            total_cost_usd=state.total_cost_usd,
            llm_call_count=state.llm_call_count,
            error=state.error,
            summary=state.summary,
            checkpoints=[
                WorkflowCheckpointView(
                    step_key=item.step_key,
                    status=item.status,
                    attempts=item.attempts,
                    cost_usd=item.cost_usd,
                    output=item.output,
                )
                for item in checkpoints
                if item.status == "succeeded"
            ],
            sent=False,
        )

    async def _drive(self, state: DailyWorkflowState) -> DailyWorkflowState:
        tracer = get_tracer()
        with tracer.start_span(
            "daily.pipeline",
            attributes={ATTR_STEP: "daily", "job_engine.run_id": state.run_id},
        ):
            return await self._drive_traced(state)

    async def _drive_traced(self, state: DailyWorkflowState) -> DailyWorkflowState:
        await self._queue.enqueue(new_task(state.run_id, state.current_node))
        current = state
        while True:
            task = await self._queue.dequeue()
            if task is None:
                return current
            try:
                current = await self._execute_task_node(current, task.node)
                await self._queue.ack(task.task_id, status="succeeded")
            except SimulatedCrash as exc:
                await self._queue.ack(task.task_id, status="failed")
                await self._mark_failed(current, str(exc))
                raise
            except Exception as exc:
                await self._queue.ack(task.task_id, status="failed")
                await self._mark_failed(current, str(exc))
                raise
            if current.status == "awaiting_approval" or current.status == "completed":
                return current
            nxt = self._graph.next_node(task.node, current)
            if nxt == GRAPH_END or nxt == task.node:
                return current
            current.current_node = nxt
            await self._ctx.checkpointer.save_state(current)
            await self._queue.enqueue(new_task(current.run_id, nxt))

    async def _execute_task_node(
        self,
        state: DailyWorkflowState,
        node: str,
    ) -> DailyWorkflowState:
        state.current_node = node
        state.status = "running"
        await self._ctx.checkpointer.save_state(state)
        node_fn = self._graph.node(node)
        tracer = get_tracer()
        with tracer.start_span(f"daily.{node}", attributes={ATTR_STEP: node}):
            return await node_fn(state)

    async def _resume_node(self, state: DailyWorkflowState) -> str:
        current = state.current_node or NODE_INGEST
        checkpoint = await self._ctx.checkpointer.succeeded(state.run_id, current)
        if checkpoint is None:
            return current
        nxt = self._graph.next_node(current, state)
        if nxt == GRAPH_END:
            return current
        return nxt

    async def _apply_approvals(self, approvals: dict[str, HumanApproval]) -> None:
        for application_id, decision in approvals.items():
            mapped: Literal["approve", "reject"] = "approve" if decision == "approved" else "reject"
            try:
                await self._ctx.applications.decide(application_id, decision=mapped)
            except ApplicationNotFoundError as exc:
                raise WorkflowNotFoundError(application_id) from exc
            except ApplicationDecisionError as exc:
                raise WorkflowConflictError(str(exc)) from exc

    async def _pending_ids(self, state: DailyWorkflowState) -> list[str]:
        pending: list[str] = []
        for application_id in state.application_ids:
            try:
                package = await self._ctx.applications.get_package(application_id)
            except ApplicationNotFoundError:
                continue
            if package.status == "pending_review":
                pending.append(application_id)
        return pending

    async def _mark_failed(self, state: DailyWorkflowState, message: str) -> None:
        latest = await self._ctx.checkpointer.load_state(state.run_id)
        target = latest or state
        target.status = "failed"
        target.error = message
        await self._ctx.checkpointer.save_state(target)


def new_unique_run_id() -> str:
    """Return a unique run id when the caller does not want the daily default."""
    return f"daily-{uuid4()}"
