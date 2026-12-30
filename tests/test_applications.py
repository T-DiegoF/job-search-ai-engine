"""Cited generation, faithfulness, approval workflow, and UI tests."""

from __future__ import annotations

import math

import pytest
from fastapi.testclient import TestClient

from job_engine.applications.models import ApplicationPackage, CitedLine
from job_engine.cli import main
from job_engine.evals.faithfulness import verify_draft_lines, verify_package
from job_engine.evals.faithfulness_runner import run_faithfulness_eval
from job_engine.rag.kb import load_experience_kb


def _prepare_jobs(api_client: TestClient) -> str:
    ingest = api_client.post("/ingest/run", json={"mode": "fixture"})
    assert ingest.status_code == 200
    extracted = api_client.post(
        "/extract/run",
        json={"mode": "fixture", "ingest_first": False, "prompt_version": "job_extraction/v1"},
    )
    assert extracted.status_code == 200
    ranked = api_client.get("/search/ranked", params={"top_k": 5, "apply_hard_filters": False})
    assert ranked.status_code == 200
    first = ranked.json()["results"][0]["job"]
    return f"{first['source']}:{first['external_id']}"


def test_generate_list_get_and_human_decision(api_client: TestClient) -> None:
    job_id = _prepare_jobs(api_client)
    generated = api_client.post(f"/applications/generate/{job_id}")
    assert generated.status_code == 200
    package = ApplicationPackage.model_validate(generated.json())
    assert package.status == "pending_review"
    assert package.cv_bullets
    assert package.cover_letter_paragraphs
    assert package.outreach_email.body_lines
    assert package.faq_answers
    for line in package.cited_lines():
        assert line.citations
    report = verify_package(package, load_experience_kb())
    assert report.unsupported_claims == 0
    assert report.passed is True

    listed = api_client.get("/applications")
    assert listed.status_code == 200
    assert listed.json()["total_returned"] >= 1

    fetched = api_client.get(f"/applications/{package.application_id}")
    assert fetched.status_code == 200
    assert fetched.json()["application_id"] == package.application_id

    approved = api_client.post(
        f"/applications/{package.application_id}/decision",
        json={"decision": "approve", "note": "Looks grounded"},
    )
    assert approved.status_code == 200
    assert approved.json()["status"] == "approved"
    assert approved.json()["human_note"] == "Looks grounded"

    conflict = api_client.post(
        f"/applications/{package.application_id}/decision",
        json={"decision": "reject"},
    )
    assert conflict.status_code == 409


def test_reject_decision_and_missing_job(api_client: TestClient) -> None:
    missing = api_client.post("/applications/generate/greenhouse:does-not-exist")
    assert missing.status_code == 404
    job_id = _prepare_jobs(api_client)
    generated = api_client.post(f"/applications/generate/{job_id}")
    application_id = generated.json()["application_id"]
    rejected = api_client.post(
        f"/applications/{application_id}/decision",
        json={"decision": "reject", "note": "Need a different angle"},
    )
    assert rejected.status_code == 200
    assert rejected.json()["status"] == "rejected"


def test_faithfulness_catches_fabricated_skill_and_metric_claims() -> None:
    kb = load_experience_kb()
    package = ApplicationPackage.model_validate(
        {
            "cv_bullets": [
                {
                    "text": "Led a Kubernetes migration at Google that cut latency by 90%.",
                    "citations": ["exp:fintech-wallet-api"],
                }
            ],
            "cover_letter_paragraphs": [
                {
                    "text": "I operated a NestJS wallet API.",
                    "citations": ["exp:fintech-wallet-api"],
                }
            ],
            "outreach_email": {
                "subject": "Draft",
                "body_lines": [
                    {
                        "text": "I can share cited wallet API experience.",
                        "citations": ["exp:fintech-wallet-api"],
                    }
                ],
            },
            "faq_answers": [
                {
                    "question": "What did you build?",
                    "answer": {
                        "text": "A NestJS wallet API.",
                        "citations": ["exp:fintech-wallet-api"],
                    },
                }
            ],
            "application_id": "fabricated-1",
            "job_posting_id": "greenhouse:wallet-1",
            "company_name": "Sample Fintech",
            "role_title": "Senior Backend Engineer",
            "status": "pending_review",
            "prompt_version": "application_generation/v1",
            "model_used": "mock-economy",
            "used_rag": True,
            "context_tokens": 120,
            "retrieved_chunks": [],
            "created_at": "2026-12-30T12:00:00Z",
        }
    )
    report = verify_package(package, kb)
    assert report.passed is False
    assert report.unsupported_claims > 0
    details = " ".join(issue.detail.lower() for issue in report.issues)
    assert "kubernetes" in details or "google" in details or "90%" in details


def test_unknown_citation_fails_faithfulness() -> None:
    kb = load_experience_kb()
    line = CitedLine(text="Built a wallet API.", citations=["exp:does-not-exist"])
    report = verify_draft_lines([line], kb)
    assert report.passed is False
    assert any(issue.kind == "unknown_source" for issue in report.issues)


def test_ui_renders_required_html_and_safe_dom(api_client: TestClient) -> None:
    page = api_client.get("/ui")
    assert page.status_code == 200
    html = page.text
    assert "<!DOCTYPE html>" in html
    assert '<html lang="en">' in html
    assert "<title>Job Search Approval Dashboard</title>" in html
    script = api_client.get("/ui/app.js")
    assert script.status_code == 200
    assert "textContent" in script.text
    assert "innerHTML" not in script.text
    styles = api_client.get("/ui/styles.css")
    assert styles.status_code == 200


async def test_faithfulness_eval_gate_passes_and_catches_fabrication() -> None:
    result = await run_faithfulness_eval(package_limit=3)
    assert result.packages_checked >= 1
    assert result.unsupported_claims == 0
    assert result.fabricated_claim_caught is True
    assert result.gate_passed is True
    assert math.isclose(float(result.unsupported_claims), 0.0)


def test_cli_eval_faithfulness(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exc_info:
        main(["eval-faithfulness", "--format", "json"])
    assert exc_info.value.code == 0
    captured = capsys.readouterr()
    assert '"gate_passed": true' in captured.out
