"""Render soak and dashboard reports as markdown or JSON."""

from __future__ import annotations

import json

from job_engine.ops.models import SoakReport


def render_soak_json(report: SoakReport) -> str:
    """Serialize a soak report as indented JSON."""
    return json.dumps(report.model_dump(mode="json"), indent=2)


def render_soak_markdown(report: SoakReport) -> str:
    """Render the unattended soak scorecard."""
    health = report.eval_health
    lines = [
        "# Production ops report",
        "",
        f"- Days succeeded: {report.days_succeeded}/{report.days_requested}",
        f"- Unattended: {str(report.unattended).lower()}",
        f"- Applications generated: {report.applications_generated}",
        f"- Total cost USD: {report.total_cost_usd}",
        f"- Cost per application USD: {report.cost_per_application_usd}",
        f"- Cache savings USD: {report.cache_savings_usd}",
        f"- Cache hit rate: {report.cache_hit_rate:.3f}",
        f"- Fallback recovered: {str(report.fallback_recovered).lower()}",
        f"- Retirement rerouted: {str(report.retirement_rerouted).lower()}",
        f"- Traces recorded: {report.traces_recorded}",
        f"- Alerts recorded: {report.alerts_recorded}",
        f"- Latency p50/p95 ms: {report.p50_latency_ms:.3f} / {report.p95_latency_ms:.3f}",
        "",
        "## Eval health",
        "",
        f"- Extraction pass rate: {health.extraction_pass_rate:.3f}",
        f"- Faithfulness unsupported claims: {health.faithfulness_unsupported_claims}",
        f"- Retrieval nDCG@10: {health.retrieval_ndcg_at_10:.3f}",
        f"- Red-team pass rate: {health.redteam_pass_rate:.3f}",
        f"- Healthy: {str(health.healthy).lower()}",
        "",
        "## Cost by stage",
        "",
        "| Stage | Calls | Cost USD |",
        "| --- | --- | --- |",
    ]
    for stage in report.dashboard.stage_costs:
        lines.append(f"| {stage.stage} | {stage.call_count} | {stage.cost_usd} |")
    lines.extend(
        [
            "",
            "## Daily results",
            "",
            "| Day | Succeeded | Applications | Cost USD | Cache hits | Fallback | Retirement |",
            "| --- | --- | --- | --- | --- | --- | --- |",
        ]
    )
    for day in report.days:
        lines.append(
            "| "
            f"{day.day} | {str(day.succeeded).lower()} | {day.applications_generated} | "
            f"{day.cost_usd} | {day.cache_hits} | {str(day.fallback_used).lower()} | "
            f"{str(day.retirement_migrated).lower()} |"
        )
    return "\n".join(lines) + "\n"
