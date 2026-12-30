"""Offline benchmark CLI produces a quantitative model-selection report."""

from __future__ import annotations

import json

import pytest

from job_engine.cli import main
from job_engine.db.telemetry_memory import InMemoryTelemetryRepository
from job_engine.llm.benchmark import (
    OFFLINE_MODELS,
    build_offline_mock,
    merge_reports,
    render_markdown,
    run_benchmark,
)
from job_engine.llm.client import InstrumentedLLMClient


async def test_offline_benchmark_recommends_a_model_per_task() -> None:
    ledger = InMemoryTelemetryRepository()
    partials = []
    for model in OFFLINE_MODELS:
        client = InstrumentedLLMClient(build_offline_mock(model), ledger, max_attempts=1)
        partials.append(await run_benchmark(client, mode="offline", models=(model,)))
    report = merge_reports("offline", partials)
    markdown = render_markdown(report)
    assert len(report.runs) == 9
    assert len(report.recommendations) == 3
    tasks = {item.task_name: item.recommended_model for item in report.recommendations}
    assert tasks["job_extraction"] == "mock-economy"
    assert tasks["profile_fit_scoring"] == "mock-balanced"
    assert tasks["company_brief"] == "mock-reasoning"
    assert "Recommendations" in markdown
    assert "mock-economy" in markdown
    stored = await ledger.list_all()
    assert len(stored) == 9


def test_cli_offline_benchmark_json(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exc_info:
        main(["llm-benchmark", "--mode", "offline", "--format", "json", "--dry-run"])
    assert exc_info.value.code == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["mode"] == "offline"
    assert payload["totals"]["success_count"] == 9
    assert len(payload["recommendations"]) == 3
