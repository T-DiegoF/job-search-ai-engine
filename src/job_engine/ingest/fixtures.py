"""Fixture-backed connectors for dry-runs and CI."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import httpx

from job_engine.domain.models import JobPosting
from job_engine.ingest.ashby import AshbyConnector
from job_engine.ingest.email_alerts import EmailAlertConnector
from job_engine.ingest.getonbrd import GetOnBoardConnector
from job_engine.ingest.greenhouse import GreenhouseConnector
from job_engine.ingest.lever import LeverConnector
from job_engine.ingest.protocol import JobConnector

_DUMMY_CLIENT = httpx.AsyncClient()


def _load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


class FixtureGreenhouseConnector:
    source = "greenhouse"

    def __init__(self, path: Path, board_token: str = "fixture") -> None:
        self.path = path
        self._inner = GreenhouseConnector(board_token, _DUMMY_CLIENT)

    async def fetch(self) -> list[JobPosting]:
        payload = _load_json(self.path)
        return self._inner.parse_payload(payload)


class FixtureLeverConnector:
    source = "lever"

    def __init__(self, path: Path, company: str = "fixture") -> None:
        self.path = path
        self._inner = LeverConnector(company, _DUMMY_CLIENT, company_name="Lever Fixture Co")

    async def fetch(self) -> list[JobPosting]:
        payload = _load_json(self.path)
        return self._inner.parse_payload(payload)


class FixtureAshbyConnector:
    source = "ashby"

    def __init__(self, path: Path, board_name: str = "fixture") -> None:
        self.path = path
        self._inner = AshbyConnector(board_name, _DUMMY_CLIENT, company_name="Ashby Fixture Co")

    async def fetch(self) -> list[JobPosting]:
        payload = _load_json(self.path)
        return self._inner.parse_payload(payload)


class FixtureGetOnBoardConnector:
    source = "getonbrd"

    def __init__(self, path: Path) -> None:
        self.path = path
        self._inner = GetOnBoardConnector(_DUMMY_CLIENT)

    async def fetch(self) -> list[JobPosting]:
        payload = _load_json(self.path)
        return self._inner.parse_payload(payload)


def build_fixture_connectors(fixtures_dir: Path) -> list[JobConnector]:
    """Create connectors that read local fixture payloads instead of the network."""
    return [
        FixtureGreenhouseConnector(fixtures_dir / "greenhouse.json"),
        FixtureLeverConnector(fixtures_dir / "lever.json"),
        FixtureAshbyConnector(fixtures_dir / "ashby.json"),
        FixtureGetOnBoardConnector(fixtures_dir / "getonbrd.json"),
        EmailAlertConnector(fixtures_dir / "emails"),
    ]
