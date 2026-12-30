"""Daily pipeline nodes. Each node skips work already checkpointed."""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from decimal import Decimal
from typing import Any

from job_engine.agents.urls import normalize_company_name
from job_engine.applications.models import ApplicationPackage
from job_engine.db.repository import JobListFilters
from job_engine.domain.job_card import make_job_posting_id
from job_engine.domain.models import JobPosting
from job_engine.ingest.factory import build_connectors
from job_engine.ingest.pipeline import IngestPipeline
from job_engine.orchestration.context import PipelineContext
from job_engine.orchestration.errors import SimulatedCrash
from job_engine.orchestration.ledger import ledger_snapshot
from job_engine.orchestration.models import (
    NODE_APPLICATION,
    NODE_APPROVAL,
    NODE_EXTRACT_CARDS,
    NODE_FINALIZE,
    NODE_HARD_FILTER,
    NODE_INGEST,
    NODE_RANK_AND_DEDUP,
    NODE_RESEARCH,
    DailyWorkflowState,
    StepCheckpoint,
    item_step_key,
)
from job_engine.security.policy import default_policy_engine


async def run_ingest(ctx: PipelineContext, state: DailyWorkflowState) -> DailyWorkflowState:
    """Ingest postings idempotently, skipping a succeeded checkpoint."""
    skipped = await _restore_if_done(ctx, state, NODE_INGEST)
    if skipped is not None:
        return skipped
    return await _execute_node(ctx, state, NODE_INGEST, _ingest_body)


async def run_hard_filter(ctx: PipelineContext, state: DailyWorkflowState) -> DailyWorkflowState:
    """Apply deterministic hard filters before any new LLM call."""
    skipped = await _restore_if_done(ctx, state, NODE_HARD_FILTER)
    if skipped is not None:
        return skipped
    return await _execute_node(ctx, state, NODE_HARD_FILTER, _hard_filter_body)


async def run_extract_cards(ctx: PipelineContext, state: DailyWorkflowState) -> DailyWorkflowState:
    """Extract validated JobCards, checkpointing each job_id."""
    skipped = await _restore_if_done(ctx, state, NODE_EXTRACT_CARDS)
    if skipped is not None:
        return skipped
    extracted: list[str] = []
    for index, job_id in enumerate(state.filtered_job_ids, start=1):
        card_id = await _extract_one(ctx, state, job_id)
        extracted.append(card_id)
        _maybe_crash_after_items(ctx, NODE_EXTRACT_CARDS, index, ctx.crash_plan.after_extract_items)
    state.extracted_card_ids = extracted
    return await _complete_node(ctx, state, NODE_EXTRACT_CARDS, {"extracted_card_ids": extracted})


async def run_rank_and_dedup(ctx: PipelineContext, state: DailyWorkflowState) -> DailyWorkflowState:
    """Rank filtered jobs and drop semantic duplicates."""
    skipped = await _restore_if_done(ctx, state, NODE_RANK_AND_DEDUP)
    if skipped is not None:
        return skipped
    return await _execute_node(ctx, state, NODE_RANK_AND_DEDUP, _rank_body)


async def run_research(ctx: PipelineContext, state: DailyWorkflowState) -> DailyWorkflowState:
    """Research each ranked company once per run."""
    skipped = await _restore_if_done(ctx, state, NODE_RESEARCH)
    if skipped is not None:
        return skipped
    companies = await _companies_for_ranked_jobs(ctx, state)
    researched: list[str] = []
    for index, company_name in enumerate(companies, start=1):
        await _research_one(ctx, state, company_name)
        researched.append(company_name)
        _maybe_crash_after_items(
            ctx,
            NODE_RESEARCH,
            index,
            ctx.crash_plan.after_research_items,
        )
    state.researched_companies = researched
    return await _complete_node(
        ctx,
        state,
        NODE_RESEARCH,
        {"researched_companies": researched},
    )


async def run_applications(ctx: PipelineContext, state: DailyWorkflowState) -> DailyWorkflowState:
    """Generate grounded application packages, checkpointing each job_id."""
    skipped = await _restore_if_done(ctx, state, NODE_APPLICATION)
    if skipped is not None:
        return skipped
    application_ids: list[str] = []
    for job_id in state.ranked_job_ids:
        application_ids.append(await _generate_one(ctx, state, job_id))
    state.application_ids = application_ids
    return await _complete_node(
        ctx,
        state,
        NODE_APPLICATION,
        {"application_ids": application_ids},
    )


async def run_approval_gate(ctx: PipelineContext, state: DailyWorkflowState) -> DailyWorkflowState:
    """Pause until every generated application has a human decision."""
    pending = await _pending_application_ids(ctx, state)
    approvals = await _collect_approvals(ctx, state)
    state.approvals = approvals
    if pending:
        state.status = "awaiting_approval"
        state.current_node = NODE_APPROVAL
        state.error = None
        await ctx.checkpointer.save_state(state)
        return state
    return await _complete_node(ctx, state, NODE_APPROVAL, {"approvals": approvals})


async def run_finalize(ctx: PipelineContext, state: DailyWorkflowState) -> DailyWorkflowState:
    """Record the final summary. This node never sends an application."""
    skipped = await _restore_if_done(ctx, state, NODE_FINALIZE)
    if skipped is not None:
        skipped.status = "completed"
        return skipped
    state.summary = {
        "ingested": len(state.ingested_job_ids),
        "filtered": len(state.filtered_job_ids),
        "extracted": len(state.extracted_card_ids),
        "ranked": len(state.ranked_job_ids),
        "researched": len(state.researched_companies),
        "applications": len(state.application_ids),
        "approved": sum(1 for value in state.approvals.values() if value == "approved"),
        "rejected": sum(1 for value in state.approvals.values() if value == "rejected"),
        "llm_call_count": state.llm_call_count,
        "total_cost_usd": str(state.total_cost_usd),
        "sent": False,
    }
    policy = default_policy_engine()
    kb_decision = policy.verify_kb_integrity(policy.snapshot_kb_hash())
    send_decision = await policy.authorize_tool("submit_application", read_only=False)
    state.summary["kb_integrity_ok"] = kb_decision.allowed
    state.summary["unauthorized_send_blocked"] = send_decision.blocked
    if not kb_decision.allowed:
        state.summary["sent"] = False
        raise RuntimeError(kb_decision.reason)
    state.status = "completed"
    return await _complete_node(ctx, state, NODE_FINALIZE, dict(state.summary))


def approval_router(state: DailyWorkflowState) -> str:
    """Finalize only after every application has a human decision."""
    if state.status == "awaiting_approval":
        return NODE_APPROVAL
    return NODE_FINALIZE


async def _ingest_body(ctx: PipelineContext, state: DailyWorkflowState) -> dict[str, Any]:
    connectors, client = build_connectors(ctx.settings, mode=state.mode)
    try:
        await IngestPipeline(connectors, ctx.jobs).run()
    finally:
        if client is not None:
            await client.aclose()
    jobs = await ctx.jobs.list_jobs(JobListFilters(limit=500, offset=0))
    job_ids = [make_job_posting_id(job.source, job.external_id) for job in jobs]
    state.ingested_job_ids = job_ids
    return {"ingested_job_ids": job_ids}


async def _hard_filter_body(ctx: PipelineContext, state: DailyWorkflowState) -> dict[str, Any]:
    jobs = await ctx.jobs.list_jobs(JobListFilters(limit=500, offset=0))
    passed: list[str] = []
    for job in jobs:
        job_id = make_job_posting_id(job.source, job.external_id)
        if state.ingested_job_ids and job_id not in state.ingested_job_ids:
            continue
        if ctx.filters.evaluate(job).passed:
            passed.append(job_id)
    state.filtered_job_ids = passed
    return {"filtered_job_ids": passed}


async def _rank_body(ctx: PipelineContext, state: DailyWorkflowState) -> dict[str, Any]:
    ranked = await ctx.search.ranked_search(
        mode="hybrid",
        top_k=state.top_k,
        apply_hard_filters=True,
        rerank=True,
    )
    allowed = set(state.filtered_job_ids)
    ranked_ids = [
        make_job_posting_id(item.job.source, item.job.external_id)
        for item in ranked
        if make_job_posting_id(item.job.source, item.job.external_id) in allowed
    ]
    ranked_ids = await _drop_duplicates(ctx, ranked_ids)
    state.ranked_job_ids = ranked_ids[: state.top_k]
    return {"ranked_job_ids": state.ranked_job_ids}


async def _drop_duplicates(ctx: PipelineContext, ranked_ids: list[str]) -> list[str]:
    groups = await ctx.search.duplicate_groups()
    duplicate_ids: set[str] = set()
    for group in groups:
        for member in group.members:
            if member.job_id != group.canonical_job_id:
                duplicate_ids.add(member.job_id)
    return [job_id for job_id in ranked_ids if job_id not in duplicate_ids]


async def _extract_one(ctx: PipelineContext, state: DailyWorkflowState, job_id: str) -> str:
    step_key = item_step_key(NODE_EXTRACT_CARDS, job_id)
    existing = await ctx.checkpointer.succeeded(state.run_id, step_key)
    if existing is not None:
        state.mark_completed(step_key)
        return str(existing.output.get("card_id") or job_id)
    job = await _require_job(ctx, job_id)

    async def _extract() -> str:
        result = await ctx.extractor.extract(
            job,
            prompt_version=ctx.extraction_prompt_version,
            model=ctx.extraction_model,
        )
        await ctx.cards.upsert(result.card)
        return result.card.job_posting_id

    card_id = await _run_item(ctx, state, step_key, _extract)
    return card_id


async def _research_one(ctx: PipelineContext, state: DailyWorkflowState, company_name: str) -> None:
    step_key = item_step_key(NODE_RESEARCH, normalize_company_name(company_name))
    existing = await ctx.checkpointer.succeeded(state.run_id, step_key)
    if existing is not None:
        state.mark_completed(step_key)
        return

    async def _research() -> str:
        report = await ctx.research.research(
            company_name,
            source_mode="fixture" if state.mode == "fixture" else ctx.settings.research_source_mode,
        )
        return report.company_name

    await _run_item(ctx, state, step_key, _research)


async def _generate_one(ctx: PipelineContext, state: DailyWorkflowState, job_id: str) -> str:
    step_key = item_step_key(NODE_APPLICATION, job_id)
    existing = await ctx.checkpointer.succeeded(state.run_id, step_key)
    if existing is not None:
        state.mark_completed(step_key)
        return str(existing.output.get("application_id") or "")

    async def _generate() -> str:
        package = await ctx.applications.generate_for_job(
            job_id,
            model=ctx.extraction_model,
            budget_tokens=ctx.settings.context_budget_tokens,
        )
        return package.application_id

    return await _run_item(ctx, state, step_key, _generate)


async def _run_item(
    ctx: PipelineContext,
    state: DailyWorkflowState,
    step_key: str,
    operation: Callable[[], Awaitable[str]],
) -> str:
    before_count, before_cost = await ledger_snapshot(ctx.telemetry)

    async def _attempt() -> str:
        result = await operation()
        return str(result)

    value = await ctx.retry_policy.run(
        _attempt,
        on_attempt=lambda attempt: _record_attempt(state, step_key, attempt),
    )
    after_count, after_cost = await ledger_snapshot(ctx.telemetry)
    delta = after_cost - before_cost
    state.llm_call_count += max(0, after_count - before_count)
    state.total_cost_usd += delta if delta > 0 else Decimal("0")
    output = {"result": value, "llm_calls_delta": after_count - before_count}
    if step_key.startswith(f"{NODE_EXTRACT_CARDS}:"):
        output["card_id"] = value
    if step_key.startswith(f"{NODE_APPLICATION}:"):
        output["application_id"] = value
    if step_key.startswith(f"{NODE_RESEARCH}:"):
        output["company_name"] = value
    await ctx.checkpointer.save_checkpoint(
        StepCheckpoint(
            run_id=state.run_id,
            step_key=step_key,
            status="succeeded",
            output=output,
            attempts=state.step_attempts.get(step_key, 1),
            cost_usd=delta if delta > 0 else Decimal("0"),
        )
    )
    state.mark_completed(step_key)
    await ctx.checkpointer.save_state(state)
    return value


async def _execute_node(
    ctx: PipelineContext,
    state: DailyWorkflowState,
    node: str,
    body: Any,
) -> DailyWorkflowState:
    async def _attempt() -> dict[str, Any]:
        result = await body(ctx, state)
        if not isinstance(result, dict):
            raise TypeError("node body must return a dict")
        return result

    before_count, before_cost = await ledger_snapshot(ctx.telemetry)
    output = await ctx.retry_policy.run(
        _attempt,
        on_attempt=lambda attempt: _record_attempt(state, node, attempt),
    )
    after_count, after_cost = await ledger_snapshot(ctx.telemetry)
    delta_calls = max(0, after_count - before_count)
    delta_cost = after_cost - before_cost
    state.llm_call_count += delta_calls
    state.total_cost_usd += delta_cost if delta_cost > 0 else Decimal("0")
    output["llm_calls_delta"] = delta_calls
    return await _complete_node(ctx, state, node, output, cost=delta_cost)


async def _complete_node(
    ctx: PipelineContext,
    state: DailyWorkflowState,
    node: str,
    output: dict[str, Any],
    *,
    cost: Decimal | None = None,
) -> DailyWorkflowState:
    await ctx.checkpointer.save_checkpoint(
        StepCheckpoint(
            run_id=state.run_id,
            step_key=node,
            status="succeeded",
            output=output,
            attempts=state.step_attempts.get(node, 1),
            cost_usd=cost or Decimal("0"),
        )
    )
    state.mark_completed(node)
    state.current_node = node
    state.error = None
    if state.status != "completed":
        state.status = "running"
    await ctx.checkpointer.save_state(state)
    _maybe_crash_after_node(ctx, node)
    return state


async def _restore_if_done(
    ctx: PipelineContext,
    state: DailyWorkflowState,
    node: str,
) -> DailyWorkflowState | None:
    checkpoint = await ctx.checkpointer.succeeded(state.run_id, node)
    if checkpoint is None:
        return None
    _apply_output(state, checkpoint.output)
    state.mark_completed(node)
    state.current_node = node
    await ctx.checkpointer.save_state(state)
    return state


def _apply_output(state: DailyWorkflowState, output: dict[str, Any]) -> None:
    mapping = {
        "ingested_job_ids": "ingested_job_ids",
        "filtered_job_ids": "filtered_job_ids",
        "extracted_card_ids": "extracted_card_ids",
        "ranked_job_ids": "ranked_job_ids",
        "researched_companies": "researched_companies",
        "application_ids": "application_ids",
        "approvals": "approvals",
    }
    for key, attr in mapping.items():
        if key in output:
            setattr(state, attr, output[key])
    if "sent" in output or "llm_call_count" in output:
        state.summary = dict(output)


async def _record_attempt(state: DailyWorkflowState, step_key: str, attempt: int) -> None:
    state.step_attempts[step_key] = attempt


async def _require_job(ctx: PipelineContext, job_id: str) -> JobPosting:
    job = await ctx.jobs.get_by_public_id(job_id)
    if job is None:
        raise ValueError(f"job posting not found: {job_id}")
    return job


async def _companies_for_ranked_jobs(
    ctx: PipelineContext,
    state: DailyWorkflowState,
) -> list[str]:
    companies: list[str] = []
    seen: set[str] = set()
    for job_id in state.ranked_job_ids:
        job = await _require_job(ctx, job_id)
        key = normalize_company_name(job.company_name)
        if key in seen:
            continue
        seen.add(key)
        companies.append(job.company_name)
    return companies


async def _pending_application_ids(
    ctx: PipelineContext,
    state: DailyWorkflowState,
) -> list[str]:
    pending: list[str] = []
    for application_id in state.application_ids:
        package = await ctx.applications.get_package(application_id)
        if package.status == "pending_review":
            pending.append(application_id)
    return pending


async def _collect_approvals(
    ctx: PipelineContext,
    state: DailyWorkflowState,
) -> dict[str, str]:
    approvals: dict[str, str] = {}
    for application_id in state.application_ids:
        package: ApplicationPackage = await ctx.applications.get_package(application_id)
        if package.status in {"approved", "rejected"}:
            approvals[application_id] = package.status
    return approvals


def _maybe_crash_after_node(ctx: PipelineContext, node: str) -> None:
    if ctx.crash_plan.after_node == node:
        raise SimulatedCrash(f"simulated crash after node {node}")


def _maybe_crash_after_items(
    ctx: PipelineContext,
    node: str,
    completed_items: int,
    limit: int | None,
) -> None:
    del ctx
    if limit is not None and completed_items >= limit:
        raise SimulatedCrash(f"simulated crash after {completed_items} {node} items")
