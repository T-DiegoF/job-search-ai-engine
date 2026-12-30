"""Markdown and JSON renderers for the Module 12 fine-tune benchmark."""

from __future__ import annotations

from job_engine.finetune.models import DatasetQualityStats, FinetuneBenchmarkReport

_TABLE_HEADER = (
    "| Strategy | Accuracy | Macro-F1 | Reject-Recall | Cost / 1k USD | "
    "p50 ms | p95 ms | Size / Quantization |\n"
    "| --- | --- | --- | --- | --- | --- | --- | --- |"
)


def render_finetune_markdown(report: FinetuneBenchmarkReport) -> str:
    """Render the 3-way quality, cost, and latency comparison table."""
    lines = [
        "# Fine-tune benchmark — distilled classifier vs best prompt",
        "",
        f"- Prompt: `{report.prompt_id}`",
        f"- Train / val / test: {report.train_size} / {report.val_size} / {report.test_size}",
        f"- Dataset leakage count: {report.dataset.leakage_count}",
        (
            f"- Float32 vs int8 accuracy: {report.quantization.float32_accuracy:.3f} / "
            f"{report.quantization.int8_accuracy:.3f}"
        ),
        (
            f"- Artifact size KB: {report.quantization.float32_size_kb:.2f} float32, "
            f"{report.quantization.int8_size_kb:.2f} int8"
        ),
        f"- Fine-tune decision: {'YES' if report.decision.should_fine_tune else 'NO'}",
        f"- Decision reason: {report.decision.reason}",
        "",
        _TABLE_HEADER,
    ]
    for metrics in report.strategies:
        lines.append(
            f"| {metrics.strategy} | {metrics.accuracy:.3f} | {metrics.macro_f1:.3f} | "
            f"{metrics.reject_recall:.3f} | {metrics.cost_per_1000_usd} | "
            f"{metrics.p50_latency_ms:.3f} | {metrics.p95_latency_ms:.3f} | "
            f"{metrics.model_size} / {metrics.quantization} |"
        )
    return "\n".join(lines) + "\n"


def render_finetune_json(report: FinetuneBenchmarkReport) -> str:
    """Serialize the benchmark report as indented JSON."""
    return report.model_dump_json(indent=2)


def render_dataset_markdown(stats: DatasetQualityStats) -> str:
    """Render dataset split quality stats."""
    lines = [
        "# Fine-tune dataset",
        "",
        f"- Total examples: {stats.total_examples}",
        f"- Unique posting hashes: {stats.unique_hashes}",
        f"- Leakage count: {stats.leakage_count}",
        "",
        "| Split | Size | strong_fit | review | reject_hard_filter | Unique hashes |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for split in stats.splits:
        counts = split.label_counts
        lines.append(
            f"| {split.split} | {split.size} | {counts.get('strong_fit', 0)} | "
            f"{counts.get('review', 0)} | {counts.get('reject_hard_filter', 0)} | "
            f"{split.unique_hashes} |"
        )
    return "\n".join(lines) + "\n"
