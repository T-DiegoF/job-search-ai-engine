"""Connector parsing tests using realistic fixture payloads."""

from __future__ import annotations

import json
from pathlib import Path

import httpx

from job_engine.domain.models import RemotePolicy
from job_engine.ingest.ashby import AshbyConnector
from job_engine.ingest.getonbrd import GetOnBoardConnector
from job_engine.ingest.greenhouse import GreenhouseConnector
from job_engine.ingest.lever import LeverConnector


def test_greenhouse_parser_normalizes_escaped_html(fixtures_dir: Path) -> None:
    payload = json.loads((fixtures_dir / "greenhouse.json").read_text(encoding="utf-8"))
    connector = GreenhouseConnector("andeslabs", httpx.AsyncClient())
    jobs = connector.parse_payload(payload)
    assert len(jobs) == 3
    remote = next(job for job in jobs if job.external_id == "101")
    assert remote.company_name == "Andes Labs"
    assert remote.remote_policy is RemotePolicy.REMOTE
    assert "100% remoto" in remote.description_raw
    assert remote.canonical_url.startswith("https://")
    assert remote.content_hash


def test_lever_parser_reads_workplace_and_salary(fixtures_dir: Path) -> None:
    payload = json.loads((fixtures_dir / "lever.json").read_text(encoding="utf-8"))
    connector = LeverConnector("pampas", httpx.AsyncClient(), company_name="Pampas")
    jobs = connector.parse_payload(payload)
    assert len(jobs) == 2
    remote = next(job for job in jobs if job.external_id == "lever-remote-ar-1")
    assert remote.remote_policy is RemotePolicy.REMOTE
    assert remote.salary_raw is not None
    hybrid = next(job for job in jobs if job.external_id == "lever-hybrid-us-2")
    assert hybrid.remote_policy is RemotePolicy.HYBRID


def test_ashby_parser_skips_unlisted_jobs(fixtures_dir: Path) -> None:
    payload = json.loads((fixtures_dir / "ashby.json").read_text(encoding="utf-8"))
    connector = AshbyConnector("fixture", httpx.AsyncClient(), company_name="Fixture")
    jobs = connector.parse_payload(payload)
    ids = {job.external_id for job in jobs}
    assert ids == {"ashby-worldwide-1", "ashby-eu-2"}
    worldwide = next(job for job in jobs if job.external_id == "ashby-worldwide-1")
    assert worldwide.remote_policy is RemotePolicy.REMOTE


def test_getonbrd_parser_expands_company_and_remote_flag(fixtures_dir: Path) -> None:
    payload = json.loads((fixtures_dir / "getonbrd.json").read_text(encoding="utf-8"))
    connector = GetOnBoardConnector(httpx.AsyncClient())
    jobs = connector.parse_payload(payload)
    assert len(jobs) == 2
    remote = next(job for job in jobs if job.company_name == "Pampas Soft")
    assert remote.remote_policy is RemotePolicy.REMOTE
    assert remote.source == "getonbrd"
    onsite = next(job for job in jobs if job.company_name == "Andes Corp")
    assert onsite.remote_policy is RemotePolicy.ONSITE
