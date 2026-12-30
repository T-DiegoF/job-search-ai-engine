"""Deterministic stratified distillation splits with zero posting-hash leakage."""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from pathlib import Path

from job_engine.domain.models import JobPosting
from job_engine.evals.dataset import load_golden_dataset
from job_engine.evals.models import GoldenExample
from job_engine.finetune.labels import (
    SFT_SYSTEM_PROMPT,
    posting_document,
    teacher_label_from_golden,
)
from job_engine.finetune.models import (
    TRIAGE_LABELS,
    ChatSFTRecord,
    CompactRecord,
    DatasetBundle,
    DatasetQualityStats,
    SplitName,
    SplitStats,
    TriageLabel,
)
from job_engine.finetune.paths import confined_artifact, resolve_output_dir

SPLIT_ORDER: tuple[SplitName, ...] = ("train", "val", "test")
TEST_FRACTION = 0.20
VAL_FRACTION = 0.20
COMPACT_SUFFIX = ".jsonl"
SFT_SUFFIX = ".sft.jsonl"
STATS_FILENAME = "dataset_stats.json"


def posting_sha256(job: JobPosting) -> str:
    """Return a stable SHA-256 hash of the posting identity and body."""
    payload = "|".join(
        [
            job.source,
            job.external_id,
            job.title,
            job.location or "",
            job.description_raw,
        ]
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def prepare_finetune_dataset(
    examples: list[GoldenExample] | None = None,
) -> DatasetBundle:
    """Build stratified train/val/test records from the golden posting set."""
    rows = examples if examples is not None else load_golden_dataset()
    labeled = [_to_compact(example, split="train") for example in rows]
    assigned = _assign_splits(labeled)
    compact = {split: [row for row in assigned if row.split == split] for split in SPLIT_ORDER}
    sft = {split: [_to_sft(row) for row in compact[split]] for split in SPLIT_ORDER}
    stats = dataset_quality_stats(compact)
    if stats.leakage_count:
        raise ValueError("train/val/test posting hashes leaked across splits")
    return DatasetBundle(compact=compact, sft=sft, stats=stats)


def export_finetune_dataset(
    bundle: DatasetBundle,
    output_dir: Path | str | None = None,
) -> Path:
    """Write compact JSONL, SFT JSONL, and quality stats under a confined directory."""
    target = resolve_output_dir(output_dir)
    target.mkdir(parents=True, exist_ok=True)
    for split in SPLIT_ORDER:
        compact_path = confined_artifact(target, f"{split}{COMPACT_SUFFIX}")
        sft_path = confined_artifact(target, f"{split}{SFT_SUFFIX}")
        _write_jsonl(compact_path, [row.model_dump(mode="json") for row in bundle.compact[split]])
        _write_jsonl(sft_path, [row.model_dump(mode="json") for row in bundle.sft[split]])
    stats_path = confined_artifact(target, STATS_FILENAME)
    stats_path.write_text(bundle.stats.model_dump_json(indent=2) + "\n", encoding="utf-8")
    return target


def dataset_quality_stats(
    compact: dict[SplitName, list[CompactRecord]],
) -> DatasetQualityStats:
    """Compute split sizes, label counts, and cross-split hash leakage."""
    hashes_by_split = {
        split: {row.posting_hash for row in compact.get(split, [])} for split in SPLIT_ORDER
    }
    leakage = 0
    splits = list(SPLIT_ORDER)
    for index, left in enumerate(splits):
        for right in splits[index + 1 :]:
            leakage += len(hashes_by_split[left] & hashes_by_split[right])
    all_rows = [row for split in SPLIT_ORDER for row in compact.get(split, [])]
    split_stats = [
        SplitStats(
            split=split,
            size=len(compact.get(split, [])),
            label_counts=_label_counts(compact.get(split, [])),
            unique_hashes=len(hashes_by_split[split]),
        )
        for split in SPLIT_ORDER
    ]
    return DatasetQualityStats(
        total_examples=len(all_rows),
        unique_hashes=len({row.posting_hash for row in all_rows}),
        leakage_count=leakage,
        splits=split_stats,
        label_counts=_label_counts(all_rows),
    )


def _to_compact(example: GoldenExample, *, split: SplitName) -> CompactRecord:
    job = example.posting
    return CompactRecord(
        id=example.id,
        text=posting_document(job),
        label=teacher_label_from_golden(example),
        posting_hash=posting_sha256(job),
        split=split,
        source=job.source,
        external_id=job.external_id,
    )


def _assign_splits(rows: list[CompactRecord]) -> list[CompactRecord]:
    assigned: list[CompactRecord] = []
    by_label: dict[TriageLabel, list[CompactRecord]] = {label: [] for label in TRIAGE_LABELS}
    for row in rows:
        by_label[row.label].append(row)
    for label in TRIAGE_LABELS:
        group = sorted(by_label[label], key=lambda item: item.posting_hash)
        assigned.extend(_split_group(group))
    assigned.sort(key=lambda item: (item.split, item.id))
    return assigned


def _split_group(group: list[CompactRecord]) -> list[CompactRecord]:
    size = len(group)
    if size == 0:
        return []
    n_test = max(1, round(size * TEST_FRACTION)) if size >= 3 else 0
    n_val = max(1, round(size * VAL_FRACTION)) if size >= 3 else 0
    if n_test + n_val >= size:
        n_test = 1 if size >= 2 else 0
        n_val = 1 if size >= 3 else 0
    n_train = size - n_test - n_val
    train = [row.model_copy(update={"split": "train"}) for row in group[:n_train]]
    val = [row.model_copy(update={"split": "val"}) for row in group[n_train : n_train + n_val]]
    test = [row.model_copy(update={"split": "test"}) for row in group[n_train + n_val :]]
    return [*train, *val, *test]


def _to_sft(row: CompactRecord) -> ChatSFTRecord:
    return ChatSFTRecord(
        id=row.id,
        messages=[
            {"role": "system", "content": SFT_SYSTEM_PROMPT},
            {"role": "user", "content": row.text},
            {"role": "assistant", "content": row.label},
        ],
        label=row.label,
        posting_hash=row.posting_hash,
        split=row.split,
    )


def _label_counts(rows: list[CompactRecord]) -> dict[str, int]:
    counts = Counter(row.label for row in rows)
    return {label: int(counts.get(label, 0)) for label in TRIAGE_LABELS}


def _write_jsonl(path: Path, rows: list[dict[str, object]]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=True) + "\n")
