"""Resolve repository-relative files independently of the process working directory."""

from __future__ import annotations

import os
from pathlib import Path

_KB_MARKER = Path("data") / "profile" / "experience_kb.json"
_PACKAGE_MARKER = Path("src") / "job_engine"


def repo_root() -> Path:
    """Return the checkout root that holds `data/` even when cwd is not the repo."""
    for candidate in _root_candidates():
        if _is_repo_root(candidate):
            return candidate
    return Path.cwd().resolve()


def resolve_repo_path(relative: Path | str) -> Path:
    """Resolve a repo-relative path from cwd first, then from the checkout root."""
    path = Path(relative)
    if path.is_absolute():
        return path
    cwd_candidate = Path.cwd() / path
    if cwd_candidate.exists():
        return cwd_candidate
    return repo_root() / path


def _root_candidates() -> list[Path]:
    candidates: list[Path] = []
    override = os.environ.get("JOB_ENGINE_ROOT")
    if override:
        candidates.append(Path(override).expanduser())
    candidates.append(Path.cwd())
    task_root = os.environ.get("LAMBDA_TASK_ROOT")
    if task_root:
        candidates.append(Path(task_root))
    candidates.append(Path("/var/task"))
    candidates.extend(Path(__file__).resolve().parents)
    unique: list[Path] = []
    seen: set[Path] = set()
    for candidate in candidates:
        resolved = candidate.expanduser().resolve()
        if resolved not in seen:
            seen.add(resolved)
            unique.append(resolved)
    return unique


def _is_repo_root(path: Path) -> bool:
    if (path / _KB_MARKER).is_file():
        return True
    return (path / "pyproject.toml").is_file() and (path / _PACKAGE_MARKER).is_dir()
