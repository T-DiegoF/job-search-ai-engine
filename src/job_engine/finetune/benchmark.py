"""Head-to-head benchmark of the best prompt, distilled classifier, and cascade."""

from __future__ import annotations

import time
from decimal import Decimal

from job_engine.config import Settings
from job_engine.db.telemetry_memory import InMemoryTelemetryRepository
from job_engine.domain.job_card import JobCardDraft
from job_engine.domain.models import JobPosting
from job_engine.evals.dataset import load_golden_dataset
from job_engine.evals.models import GoldenExample
from job_engine.extract.factory import build_extraction_client
from job_engine.extract.pipeline import JobCardExtractor
from job_engine.filters.engine import HardFilterEngine
from job_engine.finetune.classifier import JobTriageClassifier
from job_engine.finetune.dataset import prepare_finetune_dataset
from job_engine.finetune.decision import should_fine_tune
from job_engine.finetune.labels import teacher_label_from_posting
from job_engine.finetune.metrics import (
    accuracy,
    macro_f1,
    macro_precision,
    macro_recall,
    per_class_metrics,
    percentile,
    reject_recall,
)
from job_engine.finetune.models import (
    BEST_PROMPT_ID,
    CLASSIFIER_STRATEGY,
    HYBRID_STRATEGY,
    PROMPT_STRATEGY,
    CompactRecord,
    DatasetBundle,
    FinetuneBenchmarkReport,
    StrategyMetrics,
    StrategyName,
    TriageLabel,
)
from job_engine.llm.pricing import quantize_usd
from job_engine.prompts.registry import default_prompt_registry

PROMPT_MOCK_LATENCY_MS = 8.0


class TrainedTriageRuntime:
    """Process-local trained classifier plus the dataset used to fit it."""

    def __init__(self) -> None:
        self.classifier: JobTriageClassifier | None = None
        self.bundle: DatasetBundle | None = None
        self.examples_by_id: dict[str, GoldenExample] = {}

    def ensure_trained(self) -> tuple[JobTriageClassifier, DatasetBundle]:
        """Train once per process on the golden train split."""
        if self.classifier is not None and self.bundle is not None:
            return self.classifier, self.bundle
        examples = load_golden_dataset()
        self.examples_by_id = {example.id: example for example in examples}
        bundle = prepare_finetune_dataset(examples)
        classifier = JobTriageClassifier()
        classifier.fit(bundle.compact["train"], val_records=bundle.compact["val"])
        classifier.enable_int8()
        self.classifier = classifier
        self.bundle = bundle
        return classifier, bundle


_RUNTIME = TrainedTriageRuntime()


def get_triage_runtime() -> TrainedTriageRuntime:
    """Return the shared distilled-classifier runtime."""
    return _RUNTIME


def reset_triage_runtime() -> None:
    """Clear the cached classifier. Used by tests."""
    global _RUNTIME
    _RUNTIME = TrainedTriageRuntime()


async def run_finetune_benchmark(
    *,
    settings: Settings | None = None,
    prompt_id: str = BEST_PROMPT_ID,
) -> FinetuneBenchmarkReport:
    """Train on the train split and compare three strategies on held-out test rows."""
    runtime_settings = settings or Settings()
    examples = load_golden_dataset()
    examples_by_id = {example.id: example for example in examples}
    bundle = prepare_finetune_dataset(examples)
    classifier = JobTriageClassifier()
    classifier.fit(bundle.compact["train"], val_records=bundle.compact["val"])
    quant_report = classifier.quantization_report(bundle.compact["test"])
    classifier.enable_int8()
    test_rows = bundle.compact["test"]
    gold = [row.label for row in test_rows]

    prompt_preds, prompt_latencies, prompt_cost = await _run_prompt_strategy(
        test_rows,
        examples_by_id,
        settings=runtime_settings,
        prompt_id=prompt_id,
    )
    classifier_preds, classifier_latencies = _run_classifier_strategy(classifier, test_rows)
    hybrid_preds, hybrid_latencies, hybrid_cost, escalated = await _run_hybrid_strategy(
        classifier,
        test_rows,
        examples_by_id,
        settings=runtime_settings,
        prompt_id=prompt_id,
    )

    prompt_metrics = _strategy_metrics(
        PROMPT_STRATEGY,
        gold,
        prompt_preds,
        prompt_latencies,
        prompt_cost,
        model_size="frontier-or-api-prompt",
        quantization="n/a",
        example_count=len(test_rows),
    )
    classifier_metrics = _strategy_metrics(
        CLASSIFIER_STRATEGY,
        gold,
        classifier_preds,
        classifier_latencies,
        Decimal("0"),
        model_size=f"{quant_report.int8_size_kb:.2f} KB",
        quantization="INT8",
        example_count=len(test_rows),
    )
    hybrid_metrics = _strategy_metrics(
        HYBRID_STRATEGY,
        gold,
        hybrid_preds,
        hybrid_latencies,
        hybrid_cost,
        model_size=f"{quant_report.int8_size_kb:.2f} KB + {prompt_id}",
        quantization="INT8+API",
        example_count=len(test_rows),
        escalated_count=escalated,
    )
    decision = should_fine_tune(
        labeled_examples=bundle.stats.total_examples,
        prompt_macro_f1=prompt_metrics.macro_f1,
        tuned_macro_f1=classifier_metrics.macro_f1,
        prompt_cost_per_1k=prompt_metrics.cost_per_1000_usd,
        tuned_cost_per_1k=classifier_metrics.cost_per_1000_usd,
        monthly_volume=3000,
    )
    report = FinetuneBenchmarkReport(
        prompt_id=prompt_id,
        test_size=len(test_rows),
        train_size=len(bundle.compact["train"]),
        val_size=len(bundle.compact["val"]),
        strategies=[prompt_metrics, classifier_metrics, hybrid_metrics],
        quantization=quant_report,
        decision=decision,
        dataset=bundle.stats,
        classifier_trained=True,
    )
    runtime = get_triage_runtime()
    runtime.classifier = classifier
    runtime.bundle = bundle
    runtime.examples_by_id = examples_by_id
    return report


async def _run_prompt_strategy(
    rows: list[CompactRecord],
    examples_by_id: dict[str, GoldenExample],
    *,
    settings: Settings,
    prompt_id: str,
) -> tuple[list[TriageLabel], list[float], Decimal]:
    telemetry = InMemoryTelemetryRepository()
    client = build_extraction_client(
        settings.model_copy(update={"llm_mock_latency_ms": PROMPT_MOCK_LATENCY_MS}),
        telemetry,
        mode="offline",
    )
    extractor = JobCardExtractor(
        client,
        default_prompt_registry(),
        default_model=settings.llm_default_model,
        max_repair_retries=settings.extraction_max_repair_retries,
    )
    engine = HardFilterEngine()
    predictions: list[TriageLabel] = []
    latencies: list[float] = []
    try:
        for row in rows:
            job = examples_by_id[row.id].posting
            started = time.perf_counter()
            result = await extractor.extract(
                job,
                prompt_version=prompt_id,
                model=settings.llm_default_model,
            )
            label = _label_from_prompt(job, result.card, engine)
            latencies.append((time.perf_counter() - started) * 1000)
            predictions.append(label)
    finally:
        await client.aclose()
    calls = await telemetry.list_all()
    total_cost = sum((call.estimated_cost_usd for call in calls), Decimal("0"))
    return predictions, latencies, _cost_per_thousand(total_cost, len(rows))


def _run_classifier_strategy(
    classifier: JobTriageClassifier,
    rows: list[CompactRecord],
) -> tuple[list[TriageLabel], list[float]]:
    predictions: list[TriageLabel] = []
    latencies: list[float] = []
    for row in rows:
        started = time.perf_counter()
        result = classifier.classify_text(row.text, quantized=True)
        latencies.append((time.perf_counter() - started) * 1000)
        predictions.append(result.label)
    return predictions, latencies


async def _run_hybrid_strategy(
    classifier: JobTriageClassifier,
    rows: list[CompactRecord],
    examples_by_id: dict[str, GoldenExample],
    *,
    settings: Settings,
    prompt_id: str,
) -> tuple[list[TriageLabel], list[float], Decimal, int]:
    telemetry = InMemoryTelemetryRepository()
    client = build_extraction_client(
        settings.model_copy(update={"llm_mock_latency_ms": PROMPT_MOCK_LATENCY_MS}),
        telemetry,
        mode="offline",
    )
    extractor = JobCardExtractor(
        client,
        default_prompt_registry(),
        default_model=settings.llm_default_model,
        max_repair_retries=settings.extraction_max_repair_retries,
    )
    engine = HardFilterEngine()
    predictions: list[TriageLabel] = []
    latencies: list[float] = []
    escalated = 0
    try:
        for row in rows:
            job = examples_by_id[row.id].posting
            started = time.perf_counter()
            local = classifier.classify_text(row.text, quantized=True)
            label = local.label
            if local.escalate:
                escalated += 1
                extracted = await extractor.extract(
                    job,
                    prompt_version=prompt_id,
                    model=settings.llm_default_model,
                )
                label = _label_from_prompt(job, extracted.card, engine)
            latencies.append((time.perf_counter() - started) * 1000)
            predictions.append(label)
    finally:
        await client.aclose()
    calls = await telemetry.list_all()
    total_cost = sum((call.estimated_cost_usd for call in calls), Decimal("0"))
    return predictions, latencies, _cost_per_thousand(total_cost, len(rows)), escalated


def _label_from_prompt(
    job: JobPosting,
    card: JobCardDraft,
    engine: HardFilterEngine,
) -> TriageLabel:
    return teacher_label_from_posting(job, card, engine=engine)


def _strategy_metrics(
    strategy: StrategyName,
    gold: list[TriageLabel],
    predicted: list[TriageLabel],
    latencies: list[float],
    cost_per_1000: Decimal,
    *,
    model_size: str,
    quantization: str,
    example_count: int,
    escalated_count: int = 0,
) -> StrategyMetrics:
    return StrategyMetrics(
        strategy=strategy,
        accuracy=accuracy(gold, predicted),
        macro_f1=macro_f1(gold, predicted),
        reject_recall=reject_recall(gold, predicted),
        precision_macro=macro_precision(gold, predicted),
        recall_macro=macro_recall(gold, predicted),
        per_class=per_class_metrics(gold, predicted),
        cost_per_1000_usd=cost_per_1000,
        p50_latency_ms=percentile(latencies, 0.50),
        p95_latency_ms=percentile(latencies, 0.95),
        model_size=model_size,
        quantization=quantization,
        escalated_count=escalated_count,
        example_count=example_count,
    )


def _cost_per_thousand(total_cost: Decimal, example_count: int) -> Decimal:
    if example_count <= 0:
        return Decimal("0")
    return quantize_usd(total_cost * Decimal(1000) / Decimal(example_count))
