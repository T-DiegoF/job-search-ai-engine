"""Voice interview simulator, WAV round-trip, feedback, API, and CLI."""

from __future__ import annotations

import base64
import json
import math
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from job_engine.agents.factory import build_research_client
from job_engine.cli import main
from job_engine.config import Settings
from job_engine.db.cards_memory import InMemoryJobCardRepository
from job_engine.db.interviews_memory import InMemoryInterviewRepository
from job_engine.db.memory import InMemoryJobRepository
from job_engine.db.telemetry_memory import InMemoryTelemetryRepository
from job_engine.multimodal.factory import build_document_ingestor
from job_engine.multimodal.providers import MockVisionProvider
from job_engine.voice.audio import parse_wav, synthesize_wav
from job_engine.voice.factory import build_interview_simulator
from job_engine.voice.models import InterviewFeedbackReport
from job_engine.voice.providers import MockSTTProvider, MockTTSProvider
from job_engine.voice.simulator import encode_candidate_wav

FIXTURE_PDF = Path("data/fixtures/multimodal/job_posting.pdf")
SCRIPTED_ANSWERS = (
    "I owned the NestJS wallet API and sustained 12000 TPS with 40ms p99.",
    "I used Python, Django, PostgreSQL, and later NestJS services in production.",
    "The settlement pipeline processed 3.2 million events per day on SQS.",
    "I would keep ledger journals consistent in PostgreSQL and fan out work on queues.",
    "I added a Redis rate limiter after a payroll spike.",
)


def test_wav_round_trip_preserves_transcript_and_duration() -> None:
    wav = synthesize_wav("Wallet API answer")
    transcript, duration_ms = parse_wav(wav)
    assert transcript == "Wallet API answer"
    assert duration_ms > 0
    assert math.isclose(duration_ms, parse_wav(wav)[1])


@pytest.mark.asyncio
async def test_module_9_done_when_scripted_voice_interview(settings: Settings) -> None:
    jobs = InMemoryJobRepository()
    cards = InMemoryJobCardRepository()
    telemetry = InMemoryTelemetryRepository()
    sessions = InMemoryInterviewRepository()
    client = build_research_client(settings, telemetry, mode="fixture")
    vision = MockVisionProvider(latency_ms=0.0)
    try:
        ingestor = build_document_ingestor(
            settings,
            vision=vision,
            jobs=jobs,
            cards=cards,
            llm_client=client,
            telemetry=telemetry,
        )
        ingested = await ingestor.ingest_path(FIXTURE_PDF)
        simulator = build_interview_simulator(
            settings,
            jobs=jobs,
            cards=cards,
            sessions=sessions,
            llm_client=client,
            stt=MockSTTProvider(latency_ms=0.0),
            tts=MockTTSProvider(latency_ms=0.0),
            mode="fixture",
        )
        started = await simulator.start(ingested.job_posting_id, include_audio=True)
        assert started.audio_wav_base64
        first_wav = base64.b64decode(started.audio_wav_base64)
        question_text, duration_ms = parse_wav(first_wav)
        title_token = ingested.job.title.split()[0]
        assert title_token in started.question or "architecture" in started.question
        assert duration_ms > 0
        assert question_text
        session = await simulator.get_session(started.session_id)
        assert len(session.plan.questions) >= 4
        for index, answer in enumerate(SCRIPTED_ANSWERS[: len(session.plan.questions)]):
            result = await simulator.submit_turn(
                started.session_id,
                audio_wav=encode_candidate_wav(answer),
                interrupted=index == 1,
                barge_in_at_ms=250.0 if index == 1 else None,
                include_audio=True,
            )
            assert result.transcript == answer
            assert result.latency.stt_latency_ms >= 0
            assert result.latency.llm_latency_ms >= 0
            assert result.latency.tts_latency_ms >= 0
            assert result.latency.total_turn_latency_ms >= 0
            assert result.latency.turn_cost_usd >= 0
            if index == 1:
                assert result.barge_in.interrupted is True
                assert result.barge_in.tts_truncated is True
            if result.audio_wav_base64:
                spoken, spoken_ms = parse_wav(base64.b64decode(result.audio_wav_base64))
                assert spoken
                assert spoken_ms > 0
        feedback = await simulator.finish(started.session_id)
        InterviewFeedbackReport.model_validate(feedback.model_dump())
        assert 0 <= feedback.overall_score <= 100
        assert feedback.hiring_signal in {"strong_yes", "yes", "lean_yes", "lean_no", "no"}
        assert feedback.grounded_improvement_suggestions
        assert feedback.grounded_improvement_suggestions[0].source_id.startswith("exp:")
        stored = await sessions.get(started.session_id)
        assert stored is not None
        assert stored.status == "completed"
        assert stored.feedback is not None
        assert len(stored.turns) == len(session.plan.questions)
        llm_tasks = {call.task_name for call in await telemetry.list_all()}
        assert "interview_turn" in llm_tasks
        assert "interview_feedback" in llm_tasks
        assert "job_extraction" in llm_tasks
    finally:
        await client.aclose()
        await vision.aclose()


def test_multimodal_and_interview_api(api_client: TestClient) -> None:
    ingested = api_client.post(
        "/multimodal/ingest",
        json={"fixture_path": "job_posting.pdf", "vision_detail": "low"},
    )
    assert ingested.status_code == 200
    body = ingested.json()
    assert body["extraction_mode"] == "pdf_text"
    job_id = body["job_posting_id"]
    started = api_client.post("/interviews/start", json={"job_id": job_id, "include_audio": True})
    assert started.status_code == 200
    session_id = started.json()["session_id"]
    wav = encode_candidate_wav(SCRIPTED_ANSWERS[0])
    turn = api_client.post(
        f"/interviews/{session_id}/turn",
        json={
            "audio_wav_base64": base64.b64encode(wav).decode("ascii"),
            "include_audio": True,
        },
    )
    assert turn.status_code == 200
    assert turn.json()["transcript"] == SCRIPTED_ANSWERS[0]
    for answer in SCRIPTED_ANSWERS[1:]:
        follow = api_client.post(
            f"/interviews/{session_id}/turn",
            json={"transcript": answer, "include_audio": True},
        )
        assert follow.status_code == 200
    finished = api_client.post(f"/interviews/{session_id}/finish")
    assert finished.status_code == 200
    InterviewFeedbackReport.model_validate(finished.json())
    stored = api_client.get(f"/interviews/{session_id}")
    assert stored.status_code == 200
    assert stored.json()["status"] == "completed"
    traversal = api_client.post(
        "/multimodal/ingest",
        json={"fixture_path": "../job_posting.pdf"},
    )
    assert traversal.status_code == 422


def test_cli_ingest_multimodal_and_simulate_interview(
    capsys: pytest.CaptureFixture[str],
) -> None:
    with pytest.raises(SystemExit) as ingest_exit:
        main(["ingest-multimodal", "data/fixtures/multimodal/job_posting.pdf", "--dry-run"])
    assert ingest_exit.value.code == 0
    ingest_payload = json.loads(capsys.readouterr().out)
    assert ingest_payload["job"]["source"] == "multimodal_pdf"
    with pytest.raises(SystemExit) as interview_exit:
        main(
            [
                "simulate-interview",
                "--job-id",
                "multimodal_pdf:job_posting",
                "--scripted",
                "--dry-run",
            ]
        )
    assert interview_exit.value.code == 0
    output = capsys.readouterr().out
    assert "hiring_signal" in output
    assert "overall_score" in output
