"""PDF/image ingestion, magic-byte checks, vision fallback, and path safety."""

from __future__ import annotations

import math
from pathlib import Path

import pytest

from job_engine.agents.factory import build_research_client
from job_engine.config import Settings
from job_engine.db.cards_memory import InMemoryJobCardRepository
from job_engine.db.memory import InMemoryJobRepository
from job_engine.db.telemetry_memory import InMemoryTelemetryRepository
from job_engine.domain.job_card import JobCard
from job_engine.llm.client import InstrumentedLLMClient
from job_engine.multimodal.errors import UnsafePathError, UnsupportedMediaError
from job_engine.multimodal.factory import build_document_ingestor
from job_engine.multimodal.ingestor import DocumentIngestor
from job_engine.multimodal.media import MAX_IMAGE_BYTES, detect_media_kind
from job_engine.multimodal.paths import confined_file, default_fixture_dir, resolve_cli_input
from job_engine.multimodal.pdf import extract_pdf_text, pdf_has_native_text
from job_engine.multimodal.providers import MockVisionProvider

FIXTURE_DIR = Path("data/fixtures/multimodal")


def _ingestor(
    settings: Settings,
) -> tuple[
    DocumentIngestor,
    InstrumentedLLMClient,
    InMemoryJobRepository,
    InMemoryTelemetryRepository,
]:
    jobs = InMemoryJobRepository()
    cards = InMemoryJobCardRepository()
    telemetry = InMemoryTelemetryRepository()
    client = build_research_client(settings, telemetry, mode="fixture")
    vision = MockVisionProvider(latency_ms=0.0)
    ingestor = build_document_ingestor(
        settings,
        vision=vision,
        jobs=jobs,
        cards=cards,
        llm_client=client,
        telemetry=telemetry,
    )
    return ingestor, client, jobs, telemetry


@pytest.mark.asyncio
async def test_native_pdf_text_skips_vision(settings: Settings) -> None:
    payload = (FIXTURE_DIR / "job_posting.pdf").read_bytes()
    text = extract_pdf_text(payload)
    assert pdf_has_native_text(text)
    assert "Senior Backend Engineer" in text
    ingestor, client, _jobs, telemetry = _ingestor(settings)
    try:
        result = await ingestor.ingest_path(FIXTURE_DIR / "job_posting.pdf")
        assert result.extraction_mode == "pdf_text"
        assert result.job.source == "multimodal_pdf"
        assert result.job.title == "Senior Backend Engineer"
        assert result.card is not None
        JobCard.model_validate(result.card.model_dump())
        assert result.filter_result.passed is True
        assert math.isclose(float(result.estimated_cost_usd), 0.0)
        vision_calls = [
            call for call in await telemetry.list_all() if call.task_name == "multimodal_vision"
        ]
        assert vision_calls == []
    finally:
        await client.aclose()


@pytest.mark.asyncio
async def test_scanned_pdf_falls_back_to_vision(settings: Settings) -> None:
    payload = (FIXTURE_DIR / "job_posting_scanned.pdf").read_bytes()
    assert not pdf_has_native_text(extract_pdf_text(payload))
    ingestor, client, _jobs, telemetry = _ingestor(settings)
    try:
        result = await ingestor.ingest_path(
            FIXTURE_DIR / "job_posting_scanned.pdf",
            detail="high",
        )
        assert result.extraction_mode == "vision_ocr"
        assert result.vision_detail == "high"
        assert result.vision_tokens > 0
        assert result.estimated_cost_usd > 0
        assert result.card is not None
        vision_calls = [
            call for call in await telemetry.list_all() if call.task_name == "multimodal_vision"
        ]
        assert len(vision_calls) == 1
    finally:
        await client.aclose()


@pytest.mark.asyncio
async def test_png_ingestion_extracts_job_card(settings: Settings) -> None:
    payload = (FIXTURE_DIR / "job_posting.png").read_bytes()
    assert detect_media_kind(payload) == "png"
    ingestor, client, jobs, _telemetry = _ingestor(settings)
    try:
        result = await ingestor.ingest_bytes(
            payload,
            filename="job_posting.png",
        )
        assert result.job.source == "multimodal_image"
        assert result.extraction_mode == "vision_ocr"
        assert result.card is not None
        stored = await jobs.get_by_public_id(result.job_posting_id)
        assert stored is not None
        assert stored.company_name == "Andes Ledger"
    finally:
        await client.aclose()


@pytest.mark.asyncio
async def test_rejects_bad_magic_and_oversized_image(settings: Settings) -> None:
    ingestor, client, _jobs, _telemetry = _ingestor(settings)
    try:
        with pytest.raises(UnsupportedMediaError):
            await ingestor.ingest_bytes(b"not-a-document", filename="notes.txt")
        oversized = b"\x89PNG\r\n\x1a\n" + (b"\x00" * (MAX_IMAGE_BYTES + 1))
        with pytest.raises(UnsupportedMediaError):
            await ingestor.ingest_bytes(oversized, filename="huge.png")
    finally:
        await client.aclose()


def test_path_traversal_is_rejected(tmp_path: Path) -> None:
    secret = tmp_path / "secret.pdf"
    secret.write_bytes((FIXTURE_DIR / "job_posting.pdf").read_bytes())
    with pytest.raises(UnsafePathError):
        confined_file(default_fixture_dir(), "../job_posting.pdf")
    with pytest.raises(UnsafePathError):
        confined_file(default_fixture_dir(), str(secret))
    with pytest.raises(UnsafePathError):
        resolve_cli_input("/etc/passwd")
