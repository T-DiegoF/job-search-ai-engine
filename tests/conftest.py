"""Shared pytest fixtures."""

from __future__ import annotations

from collections.abc import Iterator
from datetime import UTC, datetime
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from job_engine.api.app import create_app
from job_engine.config import Settings
from job_engine.db.cards_memory import InMemoryJobCardRepository
from job_engine.db.memory import InMemoryJobRepository
from job_engine.db.telemetry_memory import InMemoryTelemetryRepository
from job_engine.domain.models import CandidateFilterProfile
from job_engine.filters.engine import HardFilterEngine
from job_engine.ops.runtime import reset_ops_runtime

FIXTURES_DIR = Path(__file__).resolve().parent / "fixtures"
FROZEN_NOW = datetime(2026, 12, 30, 12, 0, tzinfo=UTC)


@pytest.fixture(autouse=True)
def _reset_ops_runtime() -> Iterator[None]:
    reset_ops_runtime()
    yield
    reset_ops_runtime()


@pytest.fixture
def fixtures_dir() -> Path:
    return FIXTURES_DIR


@pytest.fixture
def memory_repo() -> InMemoryJobRepository:
    return InMemoryJobRepository()


@pytest.fixture
def telemetry_repo() -> InMemoryTelemetryRepository:
    return InMemoryTelemetryRepository()


@pytest.fixture
def card_repo() -> InMemoryJobCardRepository:
    return InMemoryJobCardRepository()


@pytest.fixture
def settings(fixtures_dir: Path) -> Settings:
    return Settings(
        database_url=None,
        fixtures_dir=fixtures_dir,
        email_alerts_dir=fixtures_dir / "emails",
        max_company_size=200,
        max_posting_age_days=45,
        require_remote=True,
        log_level="INFO",
    )


@pytest.fixture
def filter_engine() -> HardFilterEngine:
    return HardFilterEngine(CandidateFilterProfile(), now=FROZEN_NOW)


@pytest.fixture
def api_client(
    settings: Settings,
    memory_repo: InMemoryJobRepository,
    telemetry_repo: InMemoryTelemetryRepository,
    card_repo: InMemoryJobCardRepository,
) -> Iterator[TestClient]:
    app = create_app(
        settings=settings,
        repository=memory_repo,
        telemetry_repository=telemetry_repo,
        card_repository=card_repo,
    )
    with TestClient(app) as client:
        yield client
