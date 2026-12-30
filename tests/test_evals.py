"""Module 3 done-when tests: golden suite, degraded prompt gate, and judge calibration."""

from __future__ import annotations

import json

import pytest
from fastapi.testclient import TestClient

from job_engine.cli import main
from job_engine.evals.calibration import calibration_metrics
from job_engine.evals.dataset import EXPECTED_DATASET_SIZE, load_golden_dataset
from job_engine.evals.models import JudgeLabel
from job_engine.evals.prompts import DEGRADED_PROMPT_ID
from job_engine.evals.runner import run_evals
from job_engine.prompts.registry import default_prompt_registry


def test_golden_dataset_has_sixty_diverse_labeled_examples() -> None:
    examples = load_golden_dataset()
    assert len(examples) == EXPECTED_DATASET_SIZE
    assert len({example.id for example in examples}) == 60
    verdicts = {example.human_judge_verdict for example in examples}
    assert verdicts == {"pass", "fail"}
    assert any(example.expected_card.salary_min is None for example in examples)
    assert any(example.expected_card.english_level is None for example in examples)
    assert any(example.expected_card.work_mode == "hybrid" for example in examples)
    assert any(example.expected_card.english_level == "advanced_c1_plus" for example in examples)
    assert any(
        example.expected_card.english_level == "upper_intermediate_b2" for example in examples
    )
    currencies = {
        example.expected_card.salary_currency
        for example in examples
        if example.expected_card.salary_currency
    }
    assert {"USD", "ARS", "EUR", "CLP", "BRL", "MXN"} <= currencies
    assert any("<" in example.posting.description_raw for example in examples)
    assert all(example.expected_card.role_title for example in examples)
    dumped = examples[0].expected_card.model_dump()
    assert "salary_min" in dumped


def test_default_registry_still_exposes_only_module_two_extraction_prompts() -> None:
    assert default_prompt_registry().list_ids("job_extraction") == [
        "job_extraction/v1",
        "job_extraction/v2",
    ]


async def test_good_prompt_passes_full_eval_suite_and_regression_gate() -> None:
    result = await run_evals(prompt_version="job_extraction/v2", mode="offline")
    assert result.dataset_size == 60
    assert result.metrics.schema_validity_rate == 1.0
    assert result.metrics.null_preservation_rate >= 0.98
    assert result.metrics.work_mode_accuracy >= 0.90
    assert result.metrics.english_level_accuracy >= 0.90
    assert result.gate_passed is True
    assert result.gate_failures == []
    assert result.calibration.n == 60
    assert result.calibration.tpr >= 0.80
    assert result.calibration.tnr >= 0.80
    matrix = result.calibration.confusion_matrix
    assert matrix.true_pass + matrix.false_fail == 40
    assert matrix.true_fail + matrix.false_pass == 20


async def test_degraded_prompt_fails_eval_gate() -> None:
    result = await run_evals(prompt_version=DEGRADED_PROMPT_ID, mode="offline")
    assert result.gate_passed is False
    assert result.gate_failures
    failed_metrics = {failure.metric for failure in result.gate_failures}
    assert "null_preservation_rate" in failed_metrics or "english_level_accuracy" in failed_metrics
    assert result.metrics.null_preservation_rate < 0.98


def test_calibration_metrics_cover_passes_and_failures() -> None:
    human: list[JudgeLabel] = ["pass", "pass", "fail", "fail", "pass", "fail"]
    judge: list[JudgeLabel] = ["pass", "fail", "fail", "pass", "pass", "fail"]
    metrics = calibration_metrics(human, judge)
    assert metrics.confusion_matrix.true_pass == 2
    assert metrics.confusion_matrix.false_fail == 1
    assert metrics.confusion_matrix.false_pass == 1
    assert metrics.confusion_matrix.true_fail == 2
    assert metrics.tpr == pytest.approx(2 / 3)
    assert metrics.tnr == pytest.approx(2 / 3)
    assert metrics.precision == pytest.approx(2 / 3)
    assert metrics.f1 == pytest.approx(2 / 3)
    assert metrics.cohens_kappa == pytest.approx(1 / 3)


def test_cli_run_evals_good_prompt_exits_zero(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exc_info:
        main(
            ["run-evals", "--mode", "offline", "--prompt-version", "job_extraction/v2", "--dry-run"]
        )
    assert exc_info.value.code == 0
    output = capsys.readouterr().out
    assert "job_extraction/v2" in output
    assert "PASS" in output
    assert "Cohen's kappa" in output


def test_cli_degraded_prompt_exits_nonzero(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exc_info:
        main(
            [
                "run-evals",
                "--mode",
                "offline",
                "--prompt-version",
                DEGRADED_PROMPT_ID,
                "--dry-run",
                "--format",
                "json",
            ]
        )
    assert exc_info.value.code == 1
    payload = json.loads(capsys.readouterr().out)
    assert payload["gate_passed"] is False
    assert payload["prompt_version"] == DEGRADED_PROMPT_ID


def test_cli_compare_prompt_versions(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exc_info:
        main(
            [
                "run-evals",
                "--mode",
                "offline",
                "--compare",
                "job_extraction/v1",
                "job_extraction/v2",
                "--dry-run",
            ]
        )
    assert exc_info.value.code == 0
    output = capsys.readouterr().out
    assert "job_extraction/v1" in output
    assert "job_extraction/v2" in output


def test_evals_api_run_and_latest(api_client: TestClient) -> None:
    missing = api_client.get("/evals/latest")
    assert missing.status_code == 404
    response = api_client.post(
        "/evals/run",
        json={"mode": "offline", "prompt_version": "job_extraction/v2"},
    )
    assert response.status_code == 200
    body = response.json()
    assert body["gate_passed"] is True
    assert body["dataset_size"] == 60
    latest = api_client.get("/evals/latest")
    assert latest.status_code == 200
    assert latest.json()["prompt_version"] == "job_extraction/v2"
    telemetry = api_client.get("/llm/telemetry", params={"task_name": "eval_judge", "limit": 50})
    assert telemetry.status_code == 200
    assert telemetry.json()["total_returned"] > 0
