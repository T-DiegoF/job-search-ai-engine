"""Email-alert parser tests. LinkedIn pages are never fetched."""

from __future__ import annotations

from pathlib import Path

from job_engine.ingest.email_alerts import EmailAlertParser, is_linkedin_url


def test_linkedin_alert_extracts_job_ids_without_scraping(fixtures_dir: Path) -> None:
    raw = (fixtures_dir / "emails" / "linkedin_alert.html").read_text(encoding="utf-8")
    jobs = EmailAlertParser().parse(raw)
    ids = {job.external_id for job in jobs}
    assert ids == {"4012345678", "4098765432"}
    assert all(job.source == "email_linkedin" for job in jobs)
    assert all(is_linkedin_url(job.canonical_url) for job in jobs)
    remote = next(job for job in jobs if job.external_id == "4012345678")
    assert "Backend Python Engineer" in remote.title
    assert remote.company_name == "Pampas Analytics"


def test_bumeran_alert_extracts_numeric_id(fixtures_dir: Path) -> None:
    raw = (fixtures_dir / "emails" / "bumeran_alert.html").read_text(encoding="utf-8")
    jobs = EmailAlertParser().parse(raw)
    assert len(jobs) == 1
    job = jobs[0]
    assert job.source == "email_bumeran"
    assert job.external_id == "11223344"
    assert "Desarrollador Python Remoto" in job.title


def test_zonajobs_plain_text_alert(fixtures_dir: Path) -> None:
    raw = (fixtures_dir / "emails" / "zonajobs_alert.txt").read_text(encoding="utf-8")
    jobs = EmailAlertParser().parse(raw)
    assert len(jobs) == 1
    job = jobs[0]
    assert job.source == "email_zonajobs"
    assert job.external_id == "55667788"
    assert "zonajobs.com.ar" in job.canonical_url
    assert job.title == "Analista de Datos Semi Senior"
    assert job.company_name == "Delta Insights"
