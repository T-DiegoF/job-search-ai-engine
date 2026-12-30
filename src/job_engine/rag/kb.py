"""Load the candidate experience knowledge base from disk."""

from __future__ import annotations

import json
import os
from pathlib import Path

from job_engine.rag.models import ExperienceKnowledgeBase

DEFAULT_KB_RELATIVE = Path("data/profile/experience_kb.json")


def default_kb_path() -> Path:
    """Resolve the experience KB from env, cwd, or the source checkout."""
    override = os.environ.get("EXPERIENCE_KB_PATH")
    if override:
        return Path(override)
    cwd_candidate = Path.cwd() / DEFAULT_KB_RELATIVE
    if cwd_candidate.is_file():
        return cwd_candidate
    return Path(__file__).resolve().parents[3] / DEFAULT_KB_RELATIVE


def load_experience_kb(path: Path | None = None) -> ExperienceKnowledgeBase:
    """Load and validate the structured experience knowledge base."""
    kb_path = path or default_kb_path()
    if not kb_path.is_file():
        raise FileNotFoundError(f"Experience knowledge base not found: {kb_path}")
    payload = json.loads(kb_path.read_text(encoding="utf-8"))
    kb = ExperienceKnowledgeBase.model_validate(payload)
    if not kb.entries:
        raise ValueError(f"Experience knowledge base is empty: {kb_path}")
    source_ids = [entry.source_id for entry in kb.entries]
    if len(source_ids) != len(set(source_ids)):
        raise ValueError("Experience knowledge base contains duplicate source_id values")
    return kb
