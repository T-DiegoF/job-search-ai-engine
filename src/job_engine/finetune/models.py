"""Typed records for distillation datasets, classifier outputs, and benchmarks."""

from __future__ import annotations

from decimal import Decimal
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

TriageLabel = Literal["strong_fit", "review", "reject_hard_filter"]
SplitName = Literal["train", "val", "test"]
StrategyName = Literal["best_prompt_api", "small_tuned_classifier", "hybrid_cascade"]
QuantizationName = Literal["FP16", "Q8_0", "Q4_K_M", "AWQ", "INT8"]

TRIAGE_LABELS: tuple[TriageLabel, ...] = ("strong_fit", "review", "reject_hard_filter")
LABEL_STRONG_FIT: TriageLabel = "strong_fit"
LABEL_REVIEW: TriageLabel = "review"
LABEL_REJECT: TriageLabel = "reject_hard_filter"
BEST_PROMPT_ID = "job_extraction/v2"
CLASSIFIER_MODEL_ID = "job-triage-tfidf-int8"
PROMPT_STRATEGY: StrategyName = "best_prompt_api"
CLASSIFIER_STRATEGY: StrategyName = "small_tuned_classifier"
HYBRID_STRATEGY: StrategyName = "hybrid_cascade"


class CompactRecord(BaseModel):
    """One distilled posting used by the offline linear classifier."""

    model_config = ConfigDict(extra="forbid")

    id: str
    text: str
    label: TriageLabel
    posting_hash: str
    split: SplitName
    source: str
    external_id: str


class ChatSFTRecord(BaseModel):
    """Chat-completion SFT row for LoRA / QLoRA fine-tuning."""

    model_config = ConfigDict(extra="forbid")

    id: str
    messages: list[dict[str, str]]
    label: TriageLabel
    posting_hash: str
    split: SplitName


class SplitStats(BaseModel):
    """Counts and label distribution for one dataset split."""

    model_config = ConfigDict(extra="forbid")

    split: SplitName
    size: int
    label_counts: dict[str, int]
    unique_hashes: int


class DatasetQualityStats(BaseModel):
    """Dataset-level quality checks, including zero train/test leakage."""

    model_config = ConfigDict(extra="forbid")

    total_examples: int
    unique_hashes: int
    leakage_count: int
    splits: list[SplitStats]
    label_counts: dict[str, int]


class DatasetBundle(BaseModel):
    """Prepared train/val/test records plus quality stats."""

    model_config = ConfigDict(extra="forbid")

    compact: dict[SplitName, list[CompactRecord]]
    sft: dict[SplitName, list[ChatSFTRecord]]
    stats: DatasetQualityStats


class ClassificationResult(BaseModel):
    """Classifier prediction with calibrated confidence and escalation advice."""

    model_config = ConfigDict(extra="forbid")

    label: TriageLabel
    confidence: float = Field(ge=0.0, le=1.0)
    probabilities: dict[str, float]
    escalate: bool
    escalation_reason: str | None = None
    quantized: bool = False
    model_id: str = CLASSIFIER_MODEL_ID


class QuantizationReport(BaseModel):
    """Float32 versus int8 quality and artifact-size comparison."""

    model_config = ConfigDict(extra="forbid")

    float32_accuracy: float
    int8_accuracy: float
    float32_macro_f1: float
    int8_macro_f1: float
    float32_size_kb: float
    int8_size_kb: float
    size_reduction_ratio: float
    prediction_agreement: float


class ClassMetrics(BaseModel):
    """Precision and recall for one triage label."""

    model_config = ConfigDict(extra="forbid")

    label: TriageLabel
    precision: float
    recall: float
    support: int


class StrategyMetrics(BaseModel):
    """Quality, cost, latency, and size for one benchmark strategy."""

    model_config = ConfigDict(extra="forbid")

    strategy: StrategyName
    accuracy: float
    macro_f1: float
    reject_recall: float
    precision_macro: float
    recall_macro: float
    per_class: list[ClassMetrics]
    cost_per_1000_usd: Decimal
    p50_latency_ms: float
    p95_latency_ms: float
    model_size: str
    quantization: str
    escalated_count: int = 0
    example_count: int


class FineTuneDecision(BaseModel):
    """Programmatic recommendation for prompting versus fine-tuning."""

    model_config = ConfigDict(extra="forbid")

    should_fine_tune: bool
    reason: str
    prompt_sufficient: bool
    volume_justifies_training: bool
    labeled_examples_sufficient: bool
    quality_holds: bool


class FinetuneBenchmarkReport(BaseModel):
    """Head-to-head Module 12 benchmark on the held-out test split."""

    model_config = ConfigDict(extra="forbid")

    prompt_id: str = BEST_PROMPT_ID
    test_size: int
    train_size: int
    val_size: int
    strategies: list[StrategyMetrics]
    quantization: QuantizationReport
    decision: FineTuneDecision
    dataset: DatasetQualityStats
    classifier_trained: bool = True
