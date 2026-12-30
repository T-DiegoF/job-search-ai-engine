"""Safe path helpers for CLI state directories and checkpoint files."""

from __future__ import annotations

import re
from pathlib import Path

RUN_ID_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
_UNSAFE_PATH_MARKERS = ("\x00",)


def validate_run_id(run_id: str) -> str:
    """Return a filesystem-safe run id or raise `ValueError`."""
    text = run_id.strip()
    if not RUN_ID_PATTERN.fullmatch(text):
        raise ValueError("run_id must match ^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
    if ".." in text or "/" in text or "\\" in text:
        raise ValueError("run_id must not contain path separators or parent segments")
    return text


def resolve_state_dir(path: Path | str) -> Path:
    """Resolve a CLI or settings state directory and reject unsafe raw values."""
    raw = str(path).strip()
    if not raw:
        raise ValueError("state directory must not be empty")
    if any(marker in raw for marker in _UNSAFE_PATH_MARKERS):
        raise ValueError("state directory contains an unsafe character")
    resolved = Path(raw).expanduser().resolve()
    if resolved.exists() and not resolved.is_dir():
        raise ValueError("state directory must be a directory")
    return resolved


def confined_path(base_dir: Path, *parts: str) -> Path:
    """Join `parts` under `base_dir` and reject any path that escapes the base."""
    base = base_dir.expanduser().resolve()
    target = base.joinpath(*parts).resolve()
    if not target.is_relative_to(base):
        raise ValueError(f"path {target} escapes base directory {base}")
    return target


def safe_checkpoint_filename(step_key: str) -> str:
    """Turn a step key into a single filename segment."""
    cleaned = step_key.replace("/", "_").replace("\\", "_").replace("..", "_")
    if not cleaned or cleaned in {".", ".."}:
        raise ValueError("step_key must produce a safe checkpoint filename")
    return f"{cleaned}.checkpoint.json"
