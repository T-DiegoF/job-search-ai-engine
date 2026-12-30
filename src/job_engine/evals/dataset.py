"""Load and validate the Module 3 golden job-posting dataset."""

from __future__ import annotations

import json
import os
from pathlib import Path

from job_engine.evals.models import GoldenExample

DEFAULT_DATASET_RELATIVE = Path("data/evals/golden_job_postings.jsonl")
EXPECTED_DATASET_SIZE = 60


def default_dataset_path() -> Path:
    """Resolve the golden dataset from env, cwd, or the source checkout."""
    override = os.environ.get("EVALS_DATASET_PATH")
    if override:
        return Path(override)
    cwd_candidate = Path.cwd() / DEFAULT_DATASET_RELATIVE
    if cwd_candidate.is_file():
        return cwd_candidate
    source_candidate = Path(__file__).resolve().parents[3] / DEFAULT_DATASET_RELATIVE
    return source_candidate


def load_golden_dataset(path: Path | None = None) -> list[GoldenExample]:
    """Load JSONL examples and validate them against the golden schema."""
    dataset_path = path or default_dataset_path()
    if not dataset_path.is_file():
        raise FileNotFoundError(f"Golden dataset not found: {dataset_path}")
    examples: list[GoldenExample] = []
    with dataset_path.open(encoding="utf-8") as handle:
        for line_number, raw in enumerate(handle, start=1):
            line = raw.strip()
            if not line:
                continue
            try:
                payload = json.loads(line)
                examples.append(GoldenExample.model_validate(payload))
            except (json.JSONDecodeError, ValueError) as exc:
                raise ValueError(f"Invalid golden example on line {line_number}") from exc
    if not examples:
        raise ValueError(f"Golden dataset is empty: {dataset_path}")
    return examples
