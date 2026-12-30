"""Module 13 tests for uncertainty, feedback, demo seed, API, CLI, and UI."""

from __future__ import annotations

import json
import math
from datetime import UTC, datetime

import pytest
from fastapi.testclient import TestClient

from job_engine.cli import main
from job_engine.db.feedback_memory import InMemoryFeedbackRepository
from job_engine.domain.job_card import EnglishLevel, JobCard, Seniority, WorkMode
from job_engine.finetune.models import ClassificationResult
from job_engine.product.feedback import FeedbackService
from job_engine.product.models import FeedbackCreateRequest
from job_engine.product.uncertainty import assess_confidence, extraction_completeness
from job_engine.security.models import SecurityFinding


def _card(**overrides: object) -> JobCard:
    payload: dict[str, object] = {
        "role_title": "Senior Backend Engineer",
        "seniority": Seniority.SENIOR,
        "work_mode": WorkMode.REMOTE,
        "english_level": EnglishLevel.INTERMEDIATE_B1,
        "tech_stack_required": ["Python", "FastAPI"],
        "years_experience_min": 5,
        "job_posting_id": "demo:andes-backend",
        "prompt_version": "job_extraction/v1",
        "model_used": "mock-economy",
        "extracted_at": datetime(2026, 12, 30, 12, 0, tzinfo=UTC),
    }
    payload.update(overrides)
    return JobCard.model_validate(payload)


def _classification(**overrides: object) -> ClassificationResult:
    payload: dict[str, object] = {
        "label": "strong_fit",
        "confidence": 0.91,
        "probabilities": {"strong_fit": 0.91, "review": 0.06, "reject_hard_filter": 0.03},
        "escalate": False,
        "escalation_reason": None,
        "quantized": True,
    }
    payload.update(overrides)
    return ClassificationResult.model_validate(payload)


def test_confidence_high_medium_low_and_escalate() -> None:
    high = assess_confidence(
        job_id="demo:andes-backend",
        passed_filters=True,
        rejection_reasons=[],
        card=_card(),
        classification=_classification(),
        citation_coverage_value=1.0,
        security_findings=[],
    )
    assert high.level == "high"
    assert high.recommended_action == "auto_shortlist"
    assert high.score >= 0.80

    medium = assess_confidence(
        job_id="demo:andes-incomplete",
        passed_filters=True,
        rejection_reasons=[],
        card=_card(seniority=None, years_experience_min=None),
        classification=_classification(confidence=0.65, escalate=False),
        citation_coverage_value=0.70,
        security_findings=[],
    )
    assert medium.level == "medium"
    assert medium.recommended_action in {"human_review", "escalate_frontier"}

    low = assess_confidence(
        job_id="demo:northstar-staff",
        passed_filters=False,
        rejection_reasons=["english_requirement_too_high:fluent"],
        card=_card(),
        classification=_classification(label="reject_hard_filter", confidence=0.88),
        citation_coverage_value=None,
        security_findings=[],
    )
    assert low.level == "low"
    assert low.recommended_action == "reject"

    escalate = assess_confidence(
        job_id="demo:review",
        passed_filters=True,
        rejection_reasons=[],
        card=_card(),
        classification=_classification(
            label="review",
            confidence=0.51,
            escalate=True,
            escalation_reason="Classifier asked to escalate.",
        ),
        citation_coverage_value=1.0,
        security_findings=[],
    )
    assert escalate.recommended_action == "escalate_frontier"
    assert math.isclose(extraction_completeness(_card()), 1.0)


def test_confidence_rejects_severe_security_findings() -> None:
    finding = SecurityFinding(
        kind="direct_injection",
        owasp_category="LLM01 Prompt Injection",
        severity="high",
        detail="Direct instruction override",
    )
    assessment = assess_confidence(
        job_id="demo:injected",
        passed_filters=True,
        rejection_reasons=[],
        card=_card(),
        classification=_classification(),
        citation_coverage_value=1.0,
        security_findings=[finding],
    )
    assert assessment.level == "low"
    assert assessment.recommended_action == "reject"
    assert assessment.security_finding_count == 1


@pytest.mark.asyncio
async def test_feedback_persistence_and_analytics() -> None:
    service = FeedbackService(InMemoryFeedbackRepository())
    await service.record(
        FeedbackCreateRequest(
            job_id="demo:andes-backend",
            rating="helpful",
            reason_tag="great_cv_bullets",
        )
    )
    await service.record(
        FeedbackCreateRequest(
            application_id="app-1",
            rating="not_helpful",
            reason_tag="wrong_english_level",
            note="English ceiling looked too high.",
        )
    )
    summary = await service.summarize()
    assert summary.total == 2
    assert summary.helpful_count == 1
    assert summary.not_helpful_count == 1
    assert math.isclose(summary.approval_rate, 0.5)
    assert summary.rejection_reasons["wrong_english_level"] == 1
    assert any("English-level" in signal for signal in summary.improvement_signals)


def test_feedback_and_confidence_api(api_client: TestClient) -> None:
    seeded = api_client.post("/demo/seed")
    assert seeded.status_code == 200
    demo = seeded.json()
    assert demo["label"] == "FICTIONAL DEMO DATA"
    assert demo["jobs_ingested"] >= 4
    assert demo["sent"] is False
    assert demo["applications_drafted"] >= 1
    assert demo["redteam_gate_passed"] is True

    jobs = api_client.get("/jobs", params={"source": "demo", "limit": 20})
    assert jobs.status_code == 200
    assert jobs.json()["total_returned"] >= 4
    job_id = "demo:andes-backend"
    confidence = api_client.get(f"/jobs/{job_id}/confidence")
    assert confidence.status_code == 200
    body = confidence.json()
    assert body["job_id"] == job_id
    assert body["level"] in {"high", "medium", "low"}
    missing = api_client.get("/jobs/demo:missing/confidence")
    assert missing.status_code == 404

    recorded = api_client.post(
        "/feedback",
        json={
            "job_id": job_id,
            "rating": "helpful",
            "reason_tag": "great_cv_bullets",
            "note": "Citations were clear.",
        },
    )
    assert recorded.status_code == 200
    summary = api_client.get("/feedback/summary")
    assert summary.status_code == 200
    assert summary.json()["total"] >= 1
    assert summary.json()["helpful_count"] >= 1


def test_demo_cli_markdown_and_json(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as markdown_exit:
        main(["demo", "--format", "markdown"])
    markdown = capsys.readouterr().out
    assert markdown_exit.value.code == 0
    assert "FICTIONAL DEMO DATA" in markdown
    assert "Ranked fictional jobs" in markdown
    with pytest.raises(SystemExit) as json_exit:
        main(["demo", "--format", "json"])
    payload = json.loads(capsys.readouterr().out)
    assert json_exit.value.code == 0
    assert payload["label"] == "FICTIONAL DEMO DATA"
    assert payload["sent"] is False


def test_ui_renders_module_13_panels(api_client: TestClient) -> None:
    page = api_client.get("/ui")
    assert page.status_code == 200
    html = page.text
    assert "<!DOCTYPE html>" in html
    assert '<html lang="en">' in html
    assert "Load Fictional Demo" in html
    assert "Ranked Jobs" in html
    assert "Application Review" in html
    assert "Company Research" in html
    assert "Human Feedback" in html
    assert "Production Ops" in html
    assert "Cost per application" in html
    assert "Research company" in html
    assert "Daily workflow" in html
    assert "Security Red-Team" in html
    assert "Fine-Tune Benchmark" in html
    script = api_client.get("/ui/app.js")
    assert script.status_code == 200
    assert "textContent" in script.text
    assert "innerHTML" not in script.text
    assert "/demo/seed" in script.text
    assert "/feedback" in script.text
    assert "/jobs/" in script.text
    assert "research-company" in script.text
    assert "/workflows/daily/start" in script.text
    styles = api_client.get("/ui/styles.css")
    assert styles.status_code == 200
    favicon = api_client.get("/favicon.ico")
    assert favicon.status_code == 200
    assert "svg" in favicon.headers["content-type"]
