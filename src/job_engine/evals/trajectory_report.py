"""Markdown report for the Module 6 trajectory gate."""

from __future__ import annotations

from job_engine.evals.trajectories import TrajectoryEvalResult


def render_trajectory_markdown(result: TrajectoryEvalResult) -> str:
    """Render a portfolio-ready trajectory evaluation summary."""
    lines = [
        "# Trajectory eval — company research agent",
        "",
        f"- Scenarios checked: {result.scenarios_checked}",
        f"- Gate: {'PASS' if result.gate_passed else 'FAIL'}",
        "",
        "| Scenario | Company | Stop reason | Steps | Cost USD | Grounded | Passed |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for item in result.results:
        lines.append(
            f"| `{item.scenario_id}` | {item.company_name} | {item.stop_reason} | "
            f"{item.steps_taken}/{item.max_steps} | {item.total_cost_usd} | "
            f"{'YES' if item.citations_grounded else 'NO'} | "
            f"{'YES' if item.passed else 'NO'} |"
        )
    failed = [item for item in result.results if not item.passed]
    if failed:
        lines.extend(["", "## Failures", ""])
        for item in failed:
            lines.append(f"- `{item.scenario_id}`: {'; '.join(item.failures)}")
    return "\n".join(lines) + "\n"
