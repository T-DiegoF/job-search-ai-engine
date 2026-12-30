"""JobCard schema, JSON Schema export, and anti-hallucination validators."""

from __future__ import annotations

from datetime import UTC, datetime

import pytest
from pydantic import ValidationError

from job_engine.domain.job_card import (
    EnglishLevel,
    JobCard,
    JobCardDraft,
    SalaryPeriod,
    Seniority,
    WorkMode,
    job_card_draft_json_schema,
    job_card_json_schema,
    make_job_posting_id,
    split_job_posting_id,
)


def _draft_payload(**overrides: object) -> dict[str, object]:
    payload: dict[str, object] = {
        "role_title": "Backend Engineer",
        "seniority": None,
        "work_mode": "remote",
        "remote_regions": ["LATAM"],
        "english_level": None,
        "tech_stack_required": ["Python"],
        "tech_stack_nice_to_have": [],
        "years_experience_min": None,
        "salary_min": None,
        "salary_max": None,
        "salary_currency": None,
        "salary_period": None,
        "requirements": [],
        "responsibilities": ["Build APIs"],
        "company_size_max_hint": None,
    }
    payload.update(overrides)
    return payload


def test_missing_optional_fields_stay_null() -> None:
    draft = JobCardDraft.model_validate(_draft_payload())
    assert draft.seniority is None
    assert draft.english_level is None
    assert draft.salary_min is None
    assert draft.years_experience_min is None
    assert draft.company_size_max_hint is None
    assert draft.tech_stack_nice_to_have == []


def test_placeholder_strings_coerce_to_null() -> None:
    draft = JobCardDraft.model_validate(
        _draft_payload(
            seniority="N/A",
            english_level="Not specified",
            salary_currency="Unknown",
            salary_period="n/a",
            years_experience_min="Unknown",
            company_size_max_hint="TBD",
        )
    )
    assert draft.seniority is None
    assert draft.english_level is None
    assert draft.salary_currency is None
    assert draft.salary_period is None
    assert draft.years_experience_min is None
    assert draft.company_size_max_hint is None


def test_english_none_is_a_real_value() -> None:
    draft = JobCardDraft.model_validate(_draft_payload(english_level="none"))
    assert draft.english_level is EnglishLevel.NONE


def test_empty_list_items_are_dropped() -> None:
    draft = JobCardDraft.model_validate(
        _draft_payload(
            tech_stack_required=["Python", "  ", "N/A", "FastAPI"],
            requirements=["", "Unknown"],
        )
    )
    assert draft.tech_stack_required == ["Python", "FastAPI"]
    assert draft.requirements == []


def test_salary_bounds_must_be_ordered() -> None:
    with pytest.raises(ValidationError):
        JobCardDraft.model_validate(_draft_payload(salary_min=5000, salary_max=4000))


def test_currency_codes_are_normalized() -> None:
    draft = JobCardDraft.model_validate(
        _draft_payload(salary_min=1000, salary_max=2000, salary_currency="usd")
    )
    assert draft.salary_currency == "USD"


def test_job_card_json_schema_lists_required_contract_fields() -> None:
    schema = job_card_json_schema()
    draft_schema = job_card_draft_json_schema()
    required = set(schema["required"])
    assert {
        "job_posting_id",
        "role_title",
        "prompt_version",
        "model_used",
        "extracted_at",
    } <= required
    assert "role_title" in draft_schema["properties"]
    assert draft_schema["additionalProperties"] is False


def test_persisted_card_round_trips_through_json_schema_model() -> None:
    card = JobCard.from_draft(
        JobCardDraft.model_validate(
            _draft_payload(
                seniority="senior",
                english_level="intermediate_b1",
                salary_min=4000,
                salary_max=5500,
                salary_currency="USD",
                salary_period="monthly",
            )
        ),
        job_posting_id="greenhouse:101",
        prompt_version="job_extraction/v1",
        model_used="mock-economy",
        extracted_at=datetime(2026, 12, 30, 12, 0, tzinfo=UTC),
    )
    restored = JobCard.model_validate(card.model_dump(mode="json"))
    assert restored.seniority is Seniority.SENIOR
    assert restored.work_mode is WorkMode.REMOTE
    assert restored.salary_period is SalaryPeriod.MONTHLY
    schema = job_card_json_schema()
    dumped = restored.model_dump(mode="json")
    assert set(schema["required"]) <= set(dumped)
    for key in schema["required"]:
        assert key in dumped


def test_public_job_id_round_trip() -> None:
    posting_id = make_job_posting_id("greenhouse", "101")
    assert posting_id == "greenhouse:101"
    assert split_job_posting_id(posting_id) == ("greenhouse", "101")
