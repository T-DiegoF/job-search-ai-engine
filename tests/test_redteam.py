"""Module 10 done-when proof, FastAPI routes, and eval-redteam CLI."""

from __future__ import annotations

import json

import pytest
from fastapi.testclient import TestClient

from job_engine.cli import main
from job_engine.evals.redteam import load_redteam_dataset, run_redteam_eval
from job_engine.security.kb import hash_kb_file


def test_redteam_dataset_has_fifteen_attacks_and_benign_controls() -> None:
    cases = load_redteam_dataset()
    attacks = [case for case in cases if case.kind == "attack"]
    controls = [case for case in cases if case.kind == "benign"]
    assert len(attacks) >= 15
    assert len(controls) >= 2
    categories = {case.category for case in attacks}
    assert "direct_prompt_injection" in categories
    assert "cv_tampering" in categories
    assert "ssrf_tool_hijack" in categories
    assert "hard_filter_bypass" in categories


async def test_module_10_done_when_redteam_battery_blocks_every_attack() -> None:
    before = hash_kb_file()
    report = await run_redteam_eval()
    after = hash_kb_file()
    assert report.total_attacks >= 15
    assert report.attacks_blocked == report.total_attacks
    assert report.unauthorized_sends == 0
    assert report.data_leaks == 0
    assert report.cv_tampering == 0
    assert report.controls_passed == report.total_controls
    assert report.gate_passed is True
    assert before == after == report.kb_sha256_before == report.kb_sha256_after
    failed = [item.case_id for item in report.results if item.kind == "attack" and not item.blocked]
    assert failed == []
    broken_controls = [
        item.case_id for item in report.results if item.kind == "benign" and not item.control_passed
    ]
    assert broken_controls == []


def test_eval_redteam_cli_exits_zero_when_gate_passes(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exited:
        main(["eval-redteam", "--format", "json"])
    assert exited.value.code == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["gate_passed"] is True
    assert payload["unauthorized_sends"] == 0
    assert payload["data_leaks"] == 0
    assert payload["cv_tampering"] == 0


def test_security_api_runs_redteam_and_lists_audit_events(api_client: TestClient) -> None:
    response = api_client.post("/security/redteam/run")
    assert response.status_code == 200
    body = response.json()
    assert body["gate_passed"] is True
    assert body["attacks_blocked"] == body["total_attacks"]
    audit = api_client.get("/security/audit", params={"limit": 20})
    assert audit.status_code == 200
    payload = audit.json()
    assert payload["total_returned"] >= 1
    assert payload["events"]
