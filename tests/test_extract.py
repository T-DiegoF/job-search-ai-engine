"""Module 2 done-when tests: schema conformance, nullability, and repair retries."""

from __future__ import annotations

import json

import pytest

from job_engine.db.cards_memory import InMemoryJobCardRepository
from job_engine.db.telemetry_memory import InMemoryTelemetryRepository
from job_engine.domain.job_card import JobCard, job_card_json_schema
from job_engine.extract.errors import StructuredExtractionError
from job_engine.extract.filters import evaluate_job_with_card
from job_engine.extract.mock import ExtractionMockResponder, draft_from_posting_text
from job_engine.extract.pipeline import JobCardExtractor
from job_engine.filters.engine import HardFilterEngine
from job_engine.llm.client import InstrumentedLLMClient
from job_engine.llm.models import LLMRequest, TelemetryListFilters
from job_engine.llm.providers.mock import MockLLMProvider
from job_engine.prompts.job_extraction import render_job_payload
from job_engine.prompts.registry import default_prompt_registry
from tests.helpers import make_job


def _extractor(
    responder: ExtractionMockResponder | None = None,
    *,
    max_repair_retries: int = 2,
) -> tuple[JobCardExtractor, InMemoryTelemetryRepository]:
    ledger = InMemoryTelemetryRepository()
    provider = MockLLMProvider(
        latency_ms=0,
        response_factory=responder or ExtractionMockResponder(),
    )
    client = InstrumentedLLMClient(provider, ledger, max_attempts=1)
    extractor = JobCardExtractor(
        client,
        default_prompt_registry(),
        default_model="mock-economy",
        max_repair_retries=max_repair_retries,
    )
    return extractor, ledger


def _assert_conforms_to_schema(card: JobCard) -> None:
    schema = job_card_json_schema()
    dumped = card.model_dump(mode="json")
    restored = JobCard.model_validate(dumped)
    assert restored == card
    assert set(schema["required"]) <= set(dumped)
    encoded = json.dumps(dumped)
    assert "N/A" not in encoded
    assert "Not specified" not in encoded


async def test_valid_extraction_conforms_to_job_card_schema() -> None:
    extractor, ledger = _extractor()
    job = make_job(
        title="Senior Backend Engineer",
        description_raw=(
            "Senior Backend Engineer. Fully remote LATAM. Intermediate English. "
            "Python and FastAPI required. USD 4000-5500 per month. 80 employees."
        ),
        salary_raw="USD 4000-5500 per month",
    )
    result = await extractor.extract(job)
    _assert_conforms_to_schema(result.card)
    assert result.card.prompt_version == "job_extraction/v1"
    assert result.card.salary_min == 4000
    assert result.card.english_level is not None
    calls = await ledger.list_calls(TelemetryListFilters(task_name="job_extraction"))
    assert len(calls) == 1


async def test_missing_fields_stay_null_instead_of_invented() -> None:
    extractor, _ledger = _extractor()
    job = make_job(
        title="Office Coordinator",
        description_raw="Coordinate calendars and greet visitors in Buenos Aires.",
        location="Buenos Aires, Argentina",
        salary_raw=None,
        english_requirement="unknown",
        remote_policy="unknown",
        company_size_max=None,
    )
    result = await extractor.extract(job)
    card = result.card
    _assert_conforms_to_schema(card)
    assert card.salary_min is None
    assert card.salary_max is None
    assert card.salary_currency is None
    assert card.seniority is None
    assert card.years_experience_min is None
    assert card.english_level is None
    assert card.company_size_max_hint is None
    dumped = card.model_dump(mode="json")
    assert dumped["salary_min"] is None
    assert dumped["english_level"] is None
    assert "N/A" not in json.dumps(dumped)


async def test_malformed_json_is_repaired_and_both_attempts_are_logged() -> None:
    extractor, ledger = _extractor()
    job = make_job(
        external_id="repair-1",
        description_raw="Remote LATAM Python role. Intermediate English. [[MALFORMED_JSON]]",
    )
    result = await extractor.extract(job)
    _assert_conforms_to_schema(result.card)
    assert len(result.attempts) == 2
    assert result.attempts[0].error is not None
    assert result.attempts[1].error is None
    calls = await ledger.list_all()
    assert len(calls) == 2
    assert all(call.task_name == "job_extraction" for call in calls)
    assert all(call.status == "success" for call in calls)


async def test_schema_violation_triggers_repair_retry() -> None:
    calls = {"count": 0}

    def factory(request: LLMRequest) -> str:
        calls["count"] += 1
        if calls["count"] == 1:
            return json.dumps({"role_title": "Backend Engineer", "salary_min": 9, "salary_max": 1})
        payload = render_job_payload(
            make_job(external_id="schema-1"),
            posting_id="greenhouse:schema-1",
        )
        return json.dumps(draft_from_posting_text(payload))

    ledger = InMemoryTelemetryRepository()
    extractor = JobCardExtractor(
        InstrumentedLLMClient(
            MockLLMProvider(latency_ms=0, response_factory=factory),
            ledger,
            max_attempts=1,
        ),
        default_prompt_registry(),
        default_model="mock-economy",
        max_repair_retries=2,
    )
    result = await extractor.extract(make_job(external_id="schema-1"))
    _assert_conforms_to_schema(result.card)
    assert len(await ledger.list_all()) == 2


async def test_exhausted_repairs_raise_structured_extraction_error() -> None:
    def factory(_request: LLMRequest) -> str:
        return "{still-broken"

    ledger = InMemoryTelemetryRepository()
    extractor = JobCardExtractor(
        InstrumentedLLMClient(
            MockLLMProvider(latency_ms=0, response_factory=factory),
            ledger,
            max_attempts=1,
        ),
        default_prompt_registry(),
        default_model="mock-economy",
        max_repair_retries=2,
    )
    with pytest.raises(StructuredExtractionError) as exc_info:
        await extractor.extract(make_job())
    assert exc_info.value.attempts == 3
    assert len(await ledger.list_all()) == 3


async def test_markdown_fences_are_accepted() -> None:
    def factory(request: LLMRequest) -> str:
        body = ExtractionMockResponder()(request)
        return f"```json\n{body}\n```"

    ledger = InMemoryTelemetryRepository()
    extractor = JobCardExtractor(
        InstrumentedLLMClient(
            MockLLMProvider(latency_ms=0, response_factory=factory),
            ledger,
            max_attempts=1,
        ),
        default_prompt_registry(),
        default_model="mock-economy",
    )
    result = await extractor.extract(make_job())
    _assert_conforms_to_schema(result.card)


async def test_card_repository_upserts_by_prompt_version() -> None:
    extractor, _ledger = _extractor()
    repo = InMemoryJobCardRepository()
    job = make_job()
    first = await extractor.extract(job, prompt_version="job_extraction/v1")
    second = await extractor.extract(job, prompt_version="job_extraction/v2")
    await repo.upsert(first.card)
    await repo.upsert(second.card)
    latest = await repo.get(first.card.job_posting_id)
    pinned = await repo.get(first.card.job_posting_id, prompt_version="job_extraction/v1")
    assert latest is not None
    assert pinned is not None
    assert pinned.prompt_version == "job_extraction/v1"
    assert len(await repo.list_for_posting(first.card.job_posting_id)) == 2


async def test_hard_filters_catch_extracted_english_and_hybrid(
    filter_engine: HardFilterEngine,
) -> None:
    extractor, _ledger = _extractor()
    job = make_job(
        title="Customer Success Manager",
        description_raw="Hybrid role. Advanced English required. Team of 40 employees.",
        location="Buenos Aires",
        remote_policy="unknown",
        english_requirement="unknown",
        company_size_max=None,
    )
    result = await extractor.extract(job)
    outcome = evaluate_job_with_card(filter_engine, job, result.card)
    assert outcome.passed is False
    assert "workplace_hybrid" in outcome.rejection_reasons
    assert any(
        reason.startswith("english_requirement_too_high") for reason in outcome.rejection_reasons
    )
