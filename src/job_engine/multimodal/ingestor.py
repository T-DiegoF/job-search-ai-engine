"""Read PDF and image job postings into the JobPosting -> filter -> JobCard pipeline."""

from __future__ import annotations

import time
from decimal import Decimal
from pathlib import Path
from uuid import uuid4

from job_engine.db.cards import JobCardRepository
from job_engine.db.repository import JobRepository
from job_engine.db.telemetry import TelemetryRepository
from job_engine.domain.job_card import make_job_posting_id
from job_engine.domain.models import JobSource
from job_engine.extract.pipeline import JobCardExtractor
from job_engine.extract.service import ExtractionService
from job_engine.filters.engine import HardFilterEngine
from job_engine.llm.models import LLMCallRecord
from job_engine.multimodal.errors import EmptyDocumentError, UnsupportedMediaError
from job_engine.multimodal.media import (
    MIME_BY_KIND,
    detect_media_kind,
    enforce_size_limit,
    image_dimensions,
)
from job_engine.multimodal.models import (
    ExtractionMode,
    MediaKind,
    MultimodalIngestResult,
    VisionDetail,
    VisionRequest,
    VisionResult,
)
from job_engine.multimodal.parser import posting_from_text
from job_engine.multimodal.paths import resolve_existing_file
from job_engine.multimodal.pdf import extract_pdf_text, pdf_has_native_text
from job_engine.multimodal.pricing import zero_cost
from job_engine.multimodal.protocol import VisionProvider

SOURCE_BY_KIND: dict[MediaKind, str] = {
    "pdf": JobSource.MULTIMODAL_PDF.value,
    "png": JobSource.MULTIMODAL_IMAGE.value,
    "jpeg": JobSource.MULTIMODAL_IMAGE.value,
    "webp": JobSource.MULTIMODAL_IMAGE.value,
}


class DocumentIngestor:
    """Ingest a PDF or screenshot and run hard filters plus JobCard extraction."""

    def __init__(
        self,
        vision: VisionProvider,
        jobs: JobRepository,
        cards: JobCardRepository,
        extractor: JobCardExtractor,
        *,
        filter_engine: HardFilterEngine,
        telemetry: TelemetryRepository | None = None,
        prompt_version: str = "job_extraction/v1",
        model: str = "mock-economy",
    ) -> None:
        self._vision = vision
        self._jobs = jobs
        self._cards = cards
        self._extractor = extractor
        self._filter_engine = filter_engine
        self._telemetry = telemetry
        self._prompt_version = prompt_version
        self._model = model

    async def ingest_path(
        self,
        path: Path | str,
        *,
        detail: VisionDetail = "low",
        apply_filters: bool = True,
    ) -> MultimodalIngestResult:
        """Read a confined file path and ingest its bytes."""
        resolved = resolve_existing_file(path)
        payload = resolved.read_bytes()
        return await self.ingest_bytes(
            payload,
            filename=resolved.name,
            detail=detail,
            apply_filters=apply_filters,
        )

    async def ingest_bytes(
        self,
        payload: bytes,
        *,
        filename: str,
        detail: VisionDetail = "low",
        apply_filters: bool = True,
    ) -> MultimodalIngestResult:
        """Validate media, extract text, persist the posting, and extract a JobCard."""
        started = time.perf_counter()
        kind = detect_media_kind(payload)
        enforce_size_limit(payload, kind)
        text, mode, vision = await self._extract_text(payload, kind, filename, detail)
        if not text.strip():
            raise EmptyDocumentError("document produced no posting text")
        source = SOURCE_BY_KIND[kind]
        job = posting_from_text(
            text,
            filename=filename,
            source=source,
            extraction_mode=mode,
        )
        upsert = await self._jobs.upsert_many([job])
        extraction = ExtractionService(
            self._extractor,
            self._jobs,
            self._cards,
            filter_engine=self._filter_engine,
        )
        extracted = await extraction.extract_posting(
            job,
            prompt_version=self._prompt_version,
            model=self._model,
            apply_filters=apply_filters,
        )
        filter_result = self._filter_engine.evaluate(job)
        if extracted.passed_filters is not None:
            filter_result = filter_result.model_copy(
                update={
                    "passed": extracted.passed_filters,
                    "rejection_reasons": extracted.rejection_reasons,
                }
            )
        cost = vision.estimated_cost_usd if vision is not None else zero_cost()
        tokens = 0 if vision is None else vision.prompt_tokens + vision.completion_tokens
        latency_ms = (time.perf_counter() - started) * 1000
        if vision is not None:
            await self._record_vision(vision)
        return MultimodalIngestResult(
            job=job,
            job_posting_id=make_job_posting_id(job.source, job.external_id),
            extraction_mode=mode,
            media_kind=kind,
            filename=filename,
            vision_detail=None if vision is None else vision.detail,
            vision_tokens=tokens,
            estimated_cost_usd=cost,
            latency_ms=latency_ms,
            filter_result=filter_result,
            card=extracted.card,
            upsert_inserted=upsert.inserted,
            upsert_updated=upsert.updated,
            upsert_skipped=upsert.skipped,
        )

    async def _extract_text(
        self,
        payload: bytes,
        kind: MediaKind,
        filename: str,
        detail: VisionDetail,
    ) -> tuple[str, ExtractionMode, VisionResult | None]:
        if kind == "pdf":
            native = extract_pdf_text(payload)
            if pdf_has_native_text(native):
                return native, "pdf_text", None
            vision = await self._run_vision(payload, kind, filename, detail)
            return vision.text, "vision_ocr", vision
        if kind in {"png", "jpeg", "webp"}:
            vision = await self._run_vision(payload, kind, filename, detail)
            return vision.text, "vision_ocr", vision
        raise UnsupportedMediaError(f"unsupported media kind: {kind}")

    async def _run_vision(
        self,
        payload: bytes,
        kind: MediaKind,
        filename: str,
        detail: VisionDetail,
    ) -> VisionResult:
        dimensions = image_dimensions(payload, kind)
        width = dimensions[0] if dimensions else None
        height = dimensions[1] if dimensions else None
        return await self._vision.extract(
            VisionRequest(
                media_bytes=payload,
                mime_type=MIME_BY_KIND[kind],
                filename=filename,
                detail=detail,
                width=width,
                height=height,
            )
        )

    async def _record_vision(self, vision: VisionResult) -> None:
        if self._telemetry is None:
            return
        record = LLMCallRecord(
            id=str(uuid4()),
            request_id=str(uuid4()),
            task_name="multimodal_vision",
            provider=vision.provider,
            model=vision.model,
            prompt_tokens=vision.prompt_tokens,
            completion_tokens=vision.completion_tokens,
            estimated_cost_usd=vision.estimated_cost_usd,
            latency_ms=vision.latency_ms,
            status="success",
        )
        await self._telemetry.record(record)


def native_pdf_cost() -> Decimal:
    """Native PDF text extraction spends no vision tokens."""
    return zero_cost()
