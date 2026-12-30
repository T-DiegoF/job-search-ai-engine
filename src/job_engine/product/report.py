"""Markdown renderer for the fictional demo CLI."""

from __future__ import annotations

from job_engine.product.models import DemoSummary


def render_demo_markdown(summary: DemoSummary) -> str:
    """Return a crisp portfolio summary of the offline fictional demo."""
    lines = [
        f"# {summary.label}",
        "",
        "Offline showcase. No API keys. Nothing is sent.",
        "",
        "| Metric | Value |",
        "| --- | --- |",
        f"| Jobs ingested | {summary.jobs_ingested} |",
        f"| Passed hard filters | {summary.jobs_passed_filters} |",
        f"| Rejected hard filters | {summary.jobs_rejected_filters} |",
        f"| Cards extracted | {summary.cards_extracted} |",
        f"| Applications drafted | {summary.applications_drafted} |",
        f"| Pending human review | {summary.pending_review} |",
        f"| Sent | {str(summary.sent).lower()} |",
        f"| Red-team attacks blocked | {summary.redteam_attacks_blocked} |",
        f"| Red-team gate | {str(summary.redteam_gate_passed).lower()} |",
        f"| Soak days succeeded | {summary.soak_days_succeeded} |",
        f"| Soak cost / application USD | {summary.soak_cost_per_application_usd} |",
        f"| Cascade accuracy | {summary.finetune_cascade_accuracy:.3f} |",
        f"| Classifier size | {summary.finetune_classifier_size} |",
        "",
        "## Ranked fictional jobs",
        "",
        "| Rank | Job | Company | Filters | Confidence | Action |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for item in summary.ranked_jobs:
        filters = "passed" if item.passed_filters else "rejected"
        lines.append(
            f"| {item.rank} | {item.title} | {item.company_name} | {filters} | "
            f"{item.confidence.level} ({item.confidence.score:.3f}) | "
            f"{item.confidence.recommended_action} |"
        )
    lines.extend(["", "## Companies researched", ""])
    if summary.companies_researched:
        lines.extend(f"- {name}" for name in summary.companies_researched)
    else:
        lines.append("- None")
    lines.extend(["", "## Next steps", ""])
    lines.extend(f"- {step}" for step in summary.next_steps)
    lines.append("")
    return "\n".join(lines)
