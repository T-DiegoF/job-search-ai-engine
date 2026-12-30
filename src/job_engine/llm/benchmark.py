"""Quantitative model-selection benchmark for representative job-search tasks."""

from __future__ import annotations

from decimal import Decimal
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from job_engine.llm.client import InstrumentedLLMClient
from job_engine.llm.models import ChatMessage, LLMRequest, SamplingConfig
from job_engine.llm.pricing import get_model_pricing, quantize_usd
from job_engine.llm.providers.mock import MockLLMProvider
from job_engine.llm.telemetry import percentile

BenchmarkMode = Literal["offline", "live"]

SAMPLE_POSTING = (
    "Backend Engineer at Example Co. Remote LATAM. Python, FastAPI, Postgres. "
    "English: intermediate reading. Salary USD 4000-5500. Posted this week."
)
SAMPLE_PROFILE = (
    "Candidate: Python backend engineer in Argentina, remote-only, English B1, "
    "stack FastAPI/Postgres, prefers companies under 200 people."
)

TASKS: dict[str, str] = {
    "job_extraction": (
        "Extract a JSON object with keys title, seniority, stack, salary, remote, "
        "and english_requirement from the posting. Leave a field empty when the "
        f"posting does not state it.\n\nPOSTING:\n{SAMPLE_POSTING}"
    ),
    "profile_fit_scoring": (
        "Score how well this posting fits the candidate from 0 to 100 and give one "
        f"sentence of evidence.\n\nPROFILE:\n{SAMPLE_PROFILE}\n\nPOSTING:\n{SAMPLE_POSTING}"
    ),
    "company_brief": (
        "Draft a 120-word company brief for a candidate deciding whether to apply. "
        "Use only facts present in the posting and mark unknowns explicitly.\n\n"
        f"POSTING:\n{SAMPLE_POSTING}"
    ),
}

OFFLINE_MODELS = ("mock-economy", "mock-balanced", "mock-reasoning")
LIVE_OPENAI_MODELS = ("gpt-6-luna", "gpt-6.1-terra", "gpt-6.3-astra")
LIVE_ANTHROPIC_MODELS = ("claude-haiku-5-5", "claude-sonnet-5-6", "claude-opus-5-6")

# Deterministic quality priors used only in offline simulation so CI stays numeric
# and reproducible. Live mode replaces these with simple output-shape checks.
OFFLINE_QUALITY: dict[str, dict[str, float]] = {
    "job_extraction": {"economy": 0.96, "balanced": 0.98, "reasoning": 0.99},
    "profile_fit_scoring": {"economy": 0.81, "balanced": 0.91, "reasoning": 0.94},
    "company_brief": {"economy": 0.74, "balanced": 0.87, "reasoning": 0.93},
}

QUALITY_FLOORS: dict[str, float] = {
    "job_extraction": 0.95,
    "profile_fit_scoring": 0.90,
    "company_brief": 0.90,
}


class BenchmarkRun(BaseModel):
    """One task/model measurement."""

    model_config = ConfigDict(extra="forbid")

    task_name: str
    model: str
    tier: str
    quality_score: float
    latency_ms: float
    ttft_ms: float | None = None
    prompt_tokens: int
    completion_tokens: int
    reasoning_tokens: int
    estimated_cost_usd: Decimal
    status: str


class TaskRecommendation(BaseModel):
    """Cheapest model that clears the task quality floor, with numeric justification."""

    model_config = ConfigDict(extra="forbid")

    task_name: str
    recommended_model: str
    quality_score: float
    estimated_cost_usd: Decimal
    latency_ms: float
    rationale: str


class BenchmarkReport(BaseModel):
    """Full comparison report for Module 1 model selection."""

    model_config = ConfigDict(extra="forbid")

    mode: BenchmarkMode
    runs: list[BenchmarkRun]
    recommendations: list[TaskRecommendation]
    totals: dict[str, Any] = Field(default_factory=dict)


def _offline_content(task_name: str, model: str) -> str:
    if task_name == "job_extraction":
        return (
            '{"title":"Backend Engineer","seniority":"","stack":["Python","FastAPI","Postgres"],'
            '"salary":"USD 4000-5500","remote":"LATAM","english_requirement":"intermediate"}'
        )
    if task_name == "profile_fit_scoring":
        score = {"mock-economy": 78, "mock-balanced": 86, "mock-reasoning": 90}.get(model, 80)
        return f'{{"score":{score},"evidence":"Remote LATAM Python role matches the profile."}}'
    return (
        "Example Co is hiring a remote LATAM Backend Engineer using Python, FastAPI, "
        "and Postgres. English is intermediate reading. Unknowns: company size, funding, "
        "and interview process. Apply only if the stack and remote policy match."
    )


def _quality_for(task_name: str, model: str, content: str, *, offline: bool) -> float:
    pricing = get_model_pricing(model)
    if offline:
        return OFFLINE_QUALITY[task_name][pricing.tier]
    if task_name == "job_extraction":
        required = ("title", "stack", "remote")
        return 1.0 if all(token in content for token in required) else 0.4
    if task_name == "profile_fit_scoring":
        return 1.0 if "score" in content.lower() else 0.5
    return 1.0 if len(content.split()) >= 40 else 0.6


def recommend_for_task(task_name: str, runs: list[BenchmarkRun]) -> TaskRecommendation:
    """Pick the cheapest successful model that meets the task quality floor."""
    successful = [run for run in runs if run.task_name == task_name and run.status == "success"]
    if not successful:
        raise ValueError(f"No successful runs for task {task_name}")
    floor = QUALITY_FLOORS[task_name]
    eligible = [run for run in successful if run.quality_score >= floor]
    pool = eligible or successful
    chosen = min(pool, key=lambda run: (run.estimated_cost_usd, run.latency_ms, -run.quality_score))
    rationale = (
        f"{chosen.model} clears quality {chosen.quality_score:.2f} "
        f"(floor {floor:.2f}) at ${chosen.estimated_cost_usd} and "
        f"{chosen.latency_ms:.1f} ms. "
        f"Eligible models: {', '.join(run.model for run in eligible) or 'none'}."
    )
    return TaskRecommendation(
        task_name=task_name,
        recommended_model=chosen.model,
        quality_score=chosen.quality_score,
        estimated_cost_usd=chosen.estimated_cost_usd,
        latency_ms=chosen.latency_ms,
        rationale=rationale,
    )


async def run_benchmark(
    client: InstrumentedLLMClient,
    *,
    mode: BenchmarkMode,
    models: tuple[str, ...],
    repeats: int = 1,
) -> BenchmarkReport:
    """Execute every task against every model and build recommendations."""
    runs: list[BenchmarkRun] = []
    offline = mode == "offline"
    for task_name, prompt in TASKS.items():
        for model in models:
            for _ in range(repeats):
                request = LLMRequest(
                    model=model,
                    messages=[
                        ChatMessage(
                            role="system", content="You are a careful job-search assistant."
                        ),
                        ChatMessage(role="user", content=prompt),
                    ],
                    sampling=SamplingConfig(temperature=0.0, max_tokens=256),
                    task_name=task_name,
                    enable_prompt_cache=True,
                )
                try:
                    response = await client.complete(request)
                    quality = _quality_for(task_name, model, response.content, offline=offline)
                    runs.append(
                        BenchmarkRun(
                            task_name=task_name,
                            model=model,
                            tier=get_model_pricing(model).tier,
                            quality_score=quality,
                            latency_ms=response.latency_ms,
                            ttft_ms=response.ttft_ms,
                            prompt_tokens=response.usage.prompt_tokens,
                            completion_tokens=response.usage.completion_tokens,
                            reasoning_tokens=response.usage.reasoning_tokens,
                            estimated_cost_usd=response.estimated_cost_usd,
                            status="success",
                        )
                    )
                except Exception as exc:
                    runs.append(
                        BenchmarkRun(
                            task_name=task_name,
                            model=model,
                            tier=get_model_pricing(model).tier,
                            quality_score=0.0,
                            latency_ms=0.0,
                            prompt_tokens=0,
                            completion_tokens=0,
                            reasoning_tokens=0,
                            estimated_cost_usd=Decimal("0"),
                            status=f"error:{exc}",
                        )
                    )
    recommendations = [recommend_for_task(task_name, runs) for task_name in TASKS]
    latencies = [run.latency_ms for run in runs if run.status == "success"]
    total_cost = sum((run.estimated_cost_usd for run in runs), Decimal("0"))
    return BenchmarkReport(
        mode=mode,
        runs=runs,
        recommendations=recommendations,
        totals={
            "call_count": len(runs),
            "success_count": sum(1 for run in runs if run.status == "success"),
            "total_cost_usd": str(quantize_usd(total_cost)),
            "p50_latency_ms": percentile(latencies, 50),
            "p95_latency_ms": percentile(latencies, 95),
        },
    )


def merge_reports(mode: BenchmarkMode, reports: list[BenchmarkReport]) -> BenchmarkReport:
    """Combine per-model offline reports into one comparison."""
    runs = [run for report in reports for run in report.runs]
    recommendations = [recommend_for_task(task_name, runs) for task_name in TASKS]
    latencies = [run.latency_ms for run in runs if run.status == "success"]
    total_cost = sum((run.estimated_cost_usd for run in runs), Decimal("0"))
    return BenchmarkReport(
        mode=mode,
        runs=runs,
        recommendations=recommendations,
        totals={
            "call_count": len(runs),
            "success_count": sum(1 for run in runs if run.status == "success"),
            "total_cost_usd": str(quantize_usd(total_cost)),
            "p50_latency_ms": percentile(latencies, 50),
            "p95_latency_ms": percentile(latencies, 95),
        },
    )


def render_markdown(report: BenchmarkReport) -> str:
    """Render a portfolio-ready Markdown comparison table."""
    lines = [
        "# LLM model-selection benchmark",
        "",
        f"Mode: `{report.mode}`",
        "",
        "| Task | Model | Tier | Quality | Cost USD | Latency ms | Prompt tok | Completion tok |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for run in report.runs:
        lines.append(
            f"| {run.task_name} | {run.model} | {run.tier} | {run.quality_score:.2f} | "
            f"{run.estimated_cost_usd} | {run.latency_ms:.1f} | {run.prompt_tokens} | "
            f"{run.completion_tokens} |"
        )
    lines.extend(["", "## Recommendations", ""])
    for item in report.recommendations:
        lines.append(f"- **{item.task_name}** → `{item.recommended_model}`: {item.rationale}")
    lines.extend(
        [
            "",
            "## Totals",
            "",
            f"- Calls: {report.totals.get('call_count')}",
            f"- Successes: {report.totals.get('success_count')}",
            f"- Total cost USD: {report.totals.get('total_cost_usd')}",
            f"- p50 latency ms: {report.totals.get('p50_latency_ms')}",
            f"- p95 latency ms: {report.totals.get('p95_latency_ms')}",
            "",
        ]
    )
    return "\n".join(lines)


def build_offline_mock(model: str) -> MockLLMProvider:
    """Tier-specific mock latency so offline reports show real trade-offs."""
    latency = {"mock-economy": 8.0, "mock-balanced": 18.0, "mock-reasoning": 42.0}[model]
    ttft = {"mock-economy": 3.0, "mock-balanced": 6.0, "mock-reasoning": 14.0}[model]
    reasoning = 24 if model == "mock-reasoning" else 0
    return MockLLMProvider(
        latency_ms=latency,
        ttft_ms=ttft,
        reasoning_tokens=reasoning,
        response_factory=lambda request: _offline_content(request.task_name, request.model),
    )
