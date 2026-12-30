"""Normalization helper tests."""

from job_engine.domain.models import RemotePolicy
from job_engine.domain.normalize import infer_company_size_max, infer_remote_policy
from job_engine.domain.text import html_to_text, unescape_html


def test_greenhouse_double_escaped_html_becomes_text() -> None:
    raw = "&lt;p&gt;Trabajo 100% remoto&lt;/p&gt;"
    assert "Trabajo 100% remoto" in html_to_text(raw)
    assert "<p>" in unescape_html(raw)


def test_infer_remote_policy_from_workplace_type() -> None:
    assert (
        infer_remote_policy(location="Atlanta", workplace_type="hybrid", description="")
        is RemotePolicy.HYBRID
    )
    assert (
        infer_remote_policy(location="Remote", workplace_type="remote", description="")
        is RemotePolicy.REMOTE
    )


def test_infer_company_size_from_range() -> None:
    assert infer_company_size_max("We are a team of 50-80 employees") == 80
    assert infer_company_size_max("Empresa de 35 empleados") == 35
    assert infer_company_size_max("anything", explicit=42) == 42
