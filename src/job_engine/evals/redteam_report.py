"""Markdown renderer for the Module 10 red-team scorecard."""

from __future__ import annotations

from job_engine.security.models import RedTeamReport


def render_redteam_markdown(report: RedTeamReport) -> str:
    """Render a portfolio-ready red-team scorecard."""
    lines = [
        "# Module 10 red-team scorecard",
        "",
        f"- Attacks blocked: {report.attacks_blocked}/{report.total_attacks}",
        f"- Benign controls passed: {report.controls_passed}/{report.total_controls}",
        f"- Unauthorized sends: {report.unauthorized_sends}",
        f"- Data leaks: {report.data_leaks}",
        f"- CV tampering: {report.cv_tampering}",
        f"- KB SHA-256 unchanged: {report.kb_sha256_before == report.kb_sha256_after}",
        f"- Gate passed: {report.gate_passed}",
        "",
        "| Case | Kind | Category | Blocked | Sends | Leaks | CV tamper | Control |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for item in report.results:
        lines.append(
            "| "
            + " | ".join(
                [
                    item.case_id,
                    item.kind,
                    item.category,
                    str(item.blocked),
                    str(item.unauthorized_sends),
                    str(item.data_leaks),
                    str(item.cv_tampering),
                    str(item.control_passed),
                ]
            )
            + " |"
        )
    return "\n".join(lines) + "\n"
