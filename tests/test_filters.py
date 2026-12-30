"""Deterministic hard-filter engine tests, including English/Spanish edge cases."""

from __future__ import annotations

from datetime import UTC, datetime

from job_engine.domain.models import EnglishRequirement, RemotePolicy
from job_engine.domain.normalize import infer_english_requirement
from job_engine.filters.engine import HardFilterEngine
from tests.helpers import make_job


def test_infer_english_accepts_intermediate_and_technical_reading() -> None:
    assert (
        infer_english_requirement("Inglés intermedio requerido") is EnglishRequirement.INTERMEDIATE
    )
    assert infer_english_requirement("English B1 is enough") is EnglishRequirement.INTERMEDIATE
    assert (
        infer_english_requirement("Technical reading of English documentation")
        is EnglishRequirement.BASIC
    )
    assert infer_english_requirement("Lectura técnica de inglés") is EnglishRequirement.BASIC
    assert (
        infer_english_requirement("No language requirement. Spanish team.")
        is EnglishRequirement.NONE
    )
    assert infer_english_requirement("English is a plus") is EnglishRequirement.NONE


def test_infer_english_rejects_advanced_levels_in_english_and_spanish() -> None:
    assert infer_english_requirement("Fluent English required") is EnglishRequirement.FLUENT
    assert infer_english_requirement("Inglés fluido excluyente") is EnglishRequirement.FLUENT
    assert infer_english_requirement("Advanced English") is EnglishRequirement.ADVANCED
    assert infer_english_requirement("Inglés avanzado") is EnglishRequirement.ADVANCED
    assert infer_english_requirement("C1 English") is EnglishRequirement.ADVANCED
    assert infer_english_requirement("English C2") is EnglishRequirement.FLUENT
    assert (
        infer_english_requirement("Upper-intermediate English")
        is EnglishRequirement.UPPER_INTERMEDIATE
    )
    assert infer_english_requirement("English B2+") is EnglishRequirement.UPPER_INTERMEDIATE


def test_filter_passes_spanish_remote_latam_role(filter_engine: HardFilterEngine) -> None:
    job = make_job(
        title="Desarrollador Python",
        description_raw="Trabajo 100% remoto desde Argentina. Inglés intermedio.",
        location="Remote, Argentina",
        english_requirement=EnglishRequirement.INTERMEDIATE,
        remote_policy=RemotePolicy.REMOTE,
    )
    result = filter_engine.evaluate(job)
    assert result.passed is True
    assert result.rejection_reasons == []


def test_filter_rejects_advanced_english(filter_engine: HardFilterEngine) -> None:
    job = make_job(
        description_raw="Remote worldwide. Fluent English required.",
        english_requirement=EnglishRequirement.FLUENT,
    )
    result = filter_engine.evaluate(job)
    assert result.passed is False
    assert any(
        reason.startswith("english_requirement_too_high") for reason in result.rejection_reasons
    )


def test_filter_rejects_hybrid_and_onsite(filter_engine: HardFilterEngine) -> None:
    hybrid = make_job(remote_policy=RemotePolicy.HYBRID, location="Buenos Aires")
    onsite = make_job(external_id="job-2", remote_policy=RemotePolicy.ONSITE, location="Santiago")
    assert "workplace_hybrid" in filter_engine.evaluate(hybrid).rejection_reasons
    assert "workplace_onsite" in filter_engine.evaluate(onsite).rejection_reasons


def test_filter_rejects_us_residency_lock(filter_engine: HardFilterEngine) -> None:
    job = make_job(
        location="Remote, United States",
        description_raw="Must be authorized to work in the United States.",
        remote_policy=RemotePolicy.REMOTE,
        english_requirement=EnglishRequirement.NONE,
    )
    result = filter_engine.evaluate(job)
    assert result.passed is False
    assert "residency_locked_outside_latam" in result.rejection_reasons


def test_filter_rejects_large_company_when_size_known(filter_engine: HardFilterEngine) -> None:
    job = make_job(company_size_max=1200)
    result = filter_engine.evaluate(job)
    assert result.passed is False
    assert any(
        reason.startswith("company_size_exceeds_limit") for reason in result.rejection_reasons
    )


def test_filter_allows_unknown_company_size(filter_engine: HardFilterEngine) -> None:
    job = make_job(company_size_max=None, description_raw="Remote LATAM. Intermediate English.")
    result = filter_engine.evaluate(job)
    assert result.passed is True


def test_filter_rejects_stale_postings(filter_engine: HardFilterEngine) -> None:
    job = make_job(posted_at=datetime(2026, 9, 1, tzinfo=UTC))
    result = filter_engine.evaluate(job)
    assert result.passed is False
    assert "posting_older_than_45_days" in result.rejection_reasons


def test_filter_allows_missing_posted_at(filter_engine: HardFilterEngine) -> None:
    job = make_job(posted_at=None)
    result = filter_engine.evaluate(job)
    assert result.passed is True
