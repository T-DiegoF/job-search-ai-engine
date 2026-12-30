"""Open-model local inference, distilled job triage, and fine-tuning benchmarks."""

from job_engine.finetune.benchmark import run_finetune_benchmark
from job_engine.finetune.classifier import JobTriageClassifier
from job_engine.finetune.dataset import prepare_finetune_dataset
from job_engine.finetune.decision import should_fine_tune
from job_engine.finetune.models import (
    ClassificationResult,
    DatasetBundle,
    FinetuneBenchmarkReport,
    FineTuneDecision,
    TriageLabel,
)

__all__ = [
    "ClassificationResult",
    "DatasetBundle",
    "FineTuneDecision",
    "FinetuneBenchmarkReport",
    "JobTriageClassifier",
    "TriageLabel",
    "prepare_finetune_dataset",
    "run_finetune_benchmark",
    "should_fine_tune",
]
