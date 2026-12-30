"""Markdown report for the Module 5 faithfulness gate."""

from __future__ import annotations

from job_engine.evals.faithfulness import FaithfulnessEvalResult


def render_faithfulness_markdown(result: FaithfulnessEvalResult) -> str:
    """Render a portfolio-ready faithfulness summary."""
    lines = [
        "# Faithfulness eval — grounded application packages",
        "",
        f"- Packages checked: {result.packages_checked}",
        f"- Unsupported claims: {result.unsupported_claims}",
        f"- Fabricated claim caught: {'YES' if result.fabricated_claim_caught else 'NO'}",
        f"- Gate: {'PASS' if result.gate_passed else 'FAIL'}",
        "",
        "| Application | Unsupported claims | Passed |",
        "| --- | --- | --- |",
    ]
    for report in result.reports:
        lines.append(
            f"| `{report.application_id}` | {report.unsupported_claims} | "
            f"{'YES' if report.passed else 'NO'} |"
        )
    return "\n".join(lines) + "\n"
