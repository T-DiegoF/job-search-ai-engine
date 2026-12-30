"""Durable graph, crash/resume idempotency, retries, queue, API, and CLI."""

from __future__ import annotations

import math
from decimal import Decimal
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from job_engine.cli import main
from job_engine.config import Settings
from job_engine.orchestration.checkpointer_file import FileCheckpointer
from job_engine.orchestration.checkpointer_memory import InMemoryCheckpointer
from job_engine.orchestration.daily_pipeline import DailyPipeline
from job_engine.orchestration.errors import SimulatedCrash, TransientStepError
from job_engine.orchestration.factory import build_memory_pipeline
from job_engine.orchestration.file_runtime import DailyRuntimeSnapshot
from job_engine.orchestration.langgraph_compat import LangGraphCompatAdapter
from job_engine.orchestration.models import CrashPlan, HumanApproval, item_step_key
from job_engine.orchestration.paths import confined_path, resolve_state_dir, validate_run_id
from job_engine.orchestration.queue import InMemoryTaskQueue, new_task
from job_engine.orchestration.retry import StepRetryPolicy


async def _instant_sleeper(_delay: float) -> None:
    return None


async def _ledger(pipeline_ctx: object) -> tuple[int, Decimal]:
    telemetry = pipeline_ctx.telemetry  # type: ignore[attr-defined]
    calls = await telemetry.list_all()
    total = sum((call.estimated_cost_usd for call in calls), Decimal("0"))
    return len(calls), total


@pytest.mark.asyncio
async def test_crash_resume_does_not_repeat_llm_spend(settings: Settings) -> None:
    baseline_pipeline, baseline_ctx, baseline_client = await build_memory_pipeline(settings)
    try:
        baseline = await baseline_pipeline.start(run_id="baseline-daily", top_k=2)
        assert baseline.status == "awaiting_approval"
        baseline_calls, baseline_cost = await _ledger(baseline_ctx)
        assert baseline_calls > 0
    finally:
        await baseline_client.aclose()

    checkpointer = InMemoryCheckpointer()
    crash_pipeline, crash_ctx, crash_client = await build_memory_pipeline(
        settings,
        crash_plan=CrashPlan(after_research_items=1),
        checkpointer=checkpointer,
        retry_policy=StepRetryPolicy(sleeper=_instant_sleeper),
    )
    try:
        with pytest.raises(SimulatedCrash):
            await crash_pipeline.start(run_id="crash-daily", top_k=2)
        crashed = await checkpointer.load_state("crash-daily")
        assert crashed is not None
        assert crashed.status == "failed"
        crash_calls, crash_cost = await _ledger(crash_ctx)
        extract_at_crash = [
            call
            for call in await crash_ctx.telemetry.list_all()
            if call.task_name == "job_extraction"
        ]
        research_at_crash = [
            call
            for call in await crash_ctx.telemetry.list_all()
            if call.task_name == "company_research"
        ]
        assert crash_calls > 0
        assert research_at_crash
        researched_keys = [
            key for key in crashed.completed_steps if key.startswith("research_subagent:")
        ]
        assert len(researched_keys) == 1
    finally:
        await crash_client.aclose()

    crash_ctx.crash_plan = CrashPlan()
    fresh = DailyPipeline(crash_ctx, InMemoryTaskQueue())
    resumed = await fresh.resume("crash-daily")
    assert resumed.status == "awaiting_approval"
    resume_calls, resume_cost = await _ledger(crash_ctx)
    extract_after = [
        call for call in await crash_ctx.telemetry.list_all() if call.task_name == "job_extraction"
    ]
    research_after = [
        call
        for call in await crash_ctx.telemetry.list_all()
        if call.task_name == "company_research"
    ]
    assert len(extract_after) == len(extract_at_crash)
    assert len(research_after) > len(research_at_crash)
    assert resume_calls == baseline_calls
    assert math.isclose(float(resume_cost), float(baseline_cost))
    assert resume_calls > crash_calls
    assert resume_cost >= crash_cost

    decisions: dict[str, HumanApproval] = {
        application_id: ("approved" if index == 0 else "rejected")
        for index, application_id in enumerate(resumed.application_ids)
    }
    completed = await fresh.resume("crash-daily", approvals=decisions)
    assert completed.status == "completed"
    final_calls, final_cost = await _ledger(crash_ctx)
    assert final_calls == baseline_calls
    assert math.isclose(float(final_cost), float(baseline_cost))
    assert completed.summary.get("sent") is False


@pytest.mark.asyncio
async def test_start_is_idempotent_for_the_same_run_id(settings: Settings) -> None:
    pipeline, ctx, client = await build_memory_pipeline(settings)
    try:
        first = await pipeline.start(run_id="same-run", top_k=2)
        calls_after_first, _ = await _ledger(ctx)
        second = await pipeline.start(run_id="same-run", top_k=2)
        calls_after_second, _ = await _ledger(ctx)
        assert first.run_id == second.run_id
        assert second.status == "awaiting_approval"
        assert calls_after_second == calls_after_first
    finally:
        await client.aclose()


@pytest.mark.asyncio
async def test_bounded_step_retries_succeed_after_transient_failures() -> None:
    attempts = {"count": 0}

    async def _flaky() -> str:
        attempts["count"] += 1
        if attempts["count"] < 3:
            raise TransientStepError("temporary outage")
        return "ok"

    policy = StepRetryPolicy(max_attempts=3, sleeper=_instant_sleeper)
    result = await policy.run(_flaky)
    assert result == "ok"
    assert attempts["count"] == 3


@pytest.mark.asyncio
async def test_retry_policy_does_not_retry_simulated_crash() -> None:
    async def _crash() -> str:
        raise SimulatedCrash("cut")

    policy = StepRetryPolicy(max_attempts=3, sleeper=_instant_sleeper)
    with pytest.raises(SimulatedCrash):
        await policy.run(_crash)


@pytest.mark.asyncio
async def test_in_memory_queue_dispatches_fifo() -> None:
    queue = InMemoryTaskQueue()
    first = await queue.enqueue(new_task("run-1", "ingest"))
    second = await queue.enqueue(new_task("run-1", "hard_filter"))
    claimed_first = await queue.dequeue()
    claimed_second = await queue.dequeue()
    assert claimed_first is not None
    assert claimed_second is not None
    assert claimed_first.task_id == first.task_id
    assert claimed_second.node == "hard_filter"
    await queue.ack(claimed_first.task_id)
    await queue.ack(claimed_second.task_id, status="succeeded")
    assert await queue.dequeue() is None
    assert second.node == "hard_filter"


@pytest.mark.asyncio
async def test_extract_checkpoint_skips_completed_job(settings: Settings) -> None:
    pipeline, ctx, client = await build_memory_pipeline(
        settings,
        crash_plan=CrashPlan(after_node="extract_cards"),
    )
    try:
        with pytest.raises(SimulatedCrash):
            await pipeline.start(run_id="extract-crash", top_k=2)
        state = await ctx.checkpointer.load_state("extract-crash")
        assert state is not None
        assert "extract_cards" in state.completed_steps
        extract_calls = [
            call for call in await ctx.telemetry.list_all() if call.task_name == "job_extraction"
        ]
        ctx.crash_plan = CrashPlan()
        resumed = await DailyPipeline(ctx, InMemoryTaskQueue()).resume("extract-crash")
        extract_after = [
            call for call in await ctx.telemetry.list_all() if call.task_name == "job_extraction"
        ]
        assert resumed.status == "awaiting_approval"
        assert len(extract_after) == len(extract_calls)
        assert state.filtered_job_ids
        first_job = state.filtered_job_ids[0]
        checkpoint = await ctx.checkpointer.succeeded(
            "extract-crash",
            item_step_key("extract_cards", first_job),
        )
        assert checkpoint is not None
    finally:
        await client.aclose()


def test_workflow_api_start_get_resume(api_client: TestClient) -> None:
    started = api_client.post(
        "/workflows/daily/start",
        json={"run_id": "api-daily", "mode": "fixture", "top_k": 2},
    )
    assert started.status_code == 200
    body = started.json()
    assert body["run_id"] == "api-daily"
    assert body["status"] == "awaiting_approval"
    assert body["pending_approval_ids"]
    assert body["llm_call_count"] > 0
    assert body["sent"] is False
    generated = api_client.post(f"/applications/generate/{body['ranked_job_ids'][0]}")
    assert generated.status_code == 200
    after_unrelated = api_client.get("/workflows/api-daily")
    assert after_unrelated.json()["llm_call_count"] == body["llm_call_count"]

    fetched = api_client.get("/workflows/api-daily")
    assert fetched.status_code == 200
    assert fetched.json()["status"] == "awaiting_approval"
    assert fetched.json()["completed_steps"]

    again = api_client.post(
        "/workflows/daily/start",
        json={"run_id": "api-daily", "mode": "fixture", "top_k": 2},
    )
    assert again.status_code == 200
    assert again.json()["llm_call_count"] == body["llm_call_count"]

    paused = api_client.post("/workflows/api-daily/resume", json={})
    assert paused.status_code == 200
    assert paused.json()["status"] == "awaiting_approval"
    assert paused.json()["llm_call_count"] == body["llm_call_count"]

    approvals = {
        application_id: ("approved" if index == 0 else "rejected")
        for index, application_id in enumerate(body["application_ids"])
    }
    finished = api_client.post("/workflows/api-daily/resume", json={"approvals": approvals})
    assert finished.status_code == 200
    assert finished.json()["status"] == "completed"
    assert finished.json()["llm_call_count"] == body["llm_call_count"]
    assert finished.json()["pending_approval_ids"] == []

    missing = api_client.get("/workflows/does-not-exist")
    assert missing.status_code == 404


def test_cli_run_daily_and_resume_daily(
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
) -> None:
    state_dir = str(tmp_path / "daily")
    with pytest.raises(SystemExit) as crashed:
        main(
            [
                "run-daily",
                "--run-id",
                "cli-daily",
                "--dry-run",
                "--top-k",
                "2",
                "--crash-after-research-items",
                "1",
                "--state-dir",
                state_dir,
            ]
        )
    assert crashed.value.code == 2
    crash_payload = capsys.readouterr().out
    assert "cli-daily" in crash_payload

    with pytest.raises(SystemExit) as resumed:
        main(["resume-daily", "--run-id", "cli-daily", "--dry-run", "--state-dir", state_dir])
    assert resumed.value.code == 0
    resume_out = capsys.readouterr().out
    assert '"status": "awaiting_approval"' in resume_out
    assert '"sent": false' in resume_out

    with pytest.raises(SystemExit) as missing:
        main(["resume-daily", "--run-id", "missing-run", "--dry-run", "--state-dir", state_dir])
    assert missing.value.code == 1


def test_ui_workflow_status_uses_safe_dom(api_client: TestClient) -> None:
    page = api_client.get("/ui")
    assert page.status_code == 200
    assert "Daily workflow" in page.text
    script = api_client.get("/ui/app.js")
    assert "textContent" in script.text
    assert "innerHTML" not in script.text
    assert "/workflows/daily/start" in script.text


@pytest.mark.asyncio
async def test_langgraph_compat_boundary_exports_daily_nodes(settings: Settings) -> None:
    pipeline, _, client = await build_memory_pipeline(settings)
    try:
        spec = LangGraphCompatAdapter(pipeline.graph).spec()
        assert spec["entry_point"] == "ingest"
        assert "human_approval_gate" in spec["nodes"]
        assert spec["interrupt_before"] == ["human_approval_gate"]
        assert "langgraph" not in spec
    finally:
        await client.aclose()


def test_run_id_and_state_dir_reject_path_traversal(tmp_path: Path) -> None:
    assert validate_run_id("daily-20261230") == "daily-20261230"
    with pytest.raises(ValueError):
        validate_run_id("../etc/passwd")
    with pytest.raises(ValueError):
        validate_run_id("run/id")
    with pytest.raises(ValueError):
        validate_run_id("run\\id")

    base = resolve_state_dir(tmp_path / "daily")
    confined = confined_path(base, "runtime.json")
    assert confined.is_relative_to(base)
    with pytest.raises(ValueError):
        confined_path(base, "..", "escape.json")

    snapshot = DailyRuntimeSnapshot(base)
    checkpointer = FileCheckpointer(base / "checkpoints")
    assert snapshot._root == base
    with pytest.raises(ValueError):
        checkpointer._run_dir("../outside")


def test_cli_rejects_unsafe_run_id_and_state_dir(
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
) -> None:
    with pytest.raises(SystemExit) as bad_run:
        main(
            [
                "run-daily",
                "--run-id",
                "../escape",
                "--dry-run",
                "--state-dir",
                str(tmp_path / "daily"),
            ]
        )
    assert bad_run.value.code == 1
    assert "run_id must match" in capsys.readouterr().out
