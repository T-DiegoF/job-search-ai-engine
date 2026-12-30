"""Path confinement helpers for fine-tune datasets and classifier artifacts."""

from __future__ import annotations

from pathlib import Path

_UNSAFE_MARKERS = ("\x00",)
DEFAULT_OUTPUT_RELATIVE = Path(".job_engine") / "finetune"
ARTIFACT_FILENAME = "job_triage_classifier.json"
INT8_ARTIFACT_FILENAME = "job_triage_classifier.int8.json"


def resolve_output_dir(
    path: Path | str | None = None,
    *,
    base_dir: Path | str | None = None,
) -> Path:
    """Resolve a dataset or artifact directory under the configured base directory."""
    raw = str(path if path is not None else DEFAULT_OUTPUT_RELATIVE).strip()
    if not raw:
        raise ValueError("output directory must not be empty")
    if any(marker in raw for marker in _UNSAFE_MARKERS):
        raise ValueError("output directory contains an unsafe character")
    base = _resolve_base_dir(base_dir)
    resolved = Path(raw).expanduser().resolve()
    if resolved.exists() and not resolved.is_dir():
        raise ValueError("output directory must be a directory")
    if not resolved.is_relative_to(base):
        raise ValueError("output directory must stay inside the configured base directory")
    return resolved


def confined_artifact(base_dir: Path, filename: str) -> Path:
    """Join an artifact filename under `base_dir` and reject path escapes."""
    if not filename or filename in {".", ".."}:
        raise ValueError("artifact filename must be a single path segment")
    if "/" in filename or "\\" in filename or ".." in filename:
        raise ValueError("artifact filename must not contain path separators")
    if any(marker in filename for marker in _UNSAFE_MARKERS):
        raise ValueError("artifact filename contains an unsafe character")
    base = base_dir.expanduser().resolve()
    target = (base / filename).resolve()
    if not target.is_relative_to(base):
        raise ValueError(f"path {target} escapes base directory {base}")
    return target


def default_output_dir() -> Path:
    """Return the default gitignored fine-tune working directory."""
    return resolve_output_dir(Path.cwd() / DEFAULT_OUTPUT_RELATIVE)


def _resolve_base_dir(base_dir: Path | str | None) -> Path:
    raw = str(base_dir if base_dir is not None else Path.cwd()).strip()
    if not raw:
        raise ValueError("base directory must not be empty")
    if any(marker in raw for marker in _UNSAFE_MARKERS):
        raise ValueError("base directory contains an unsafe character")
    return Path(raw).expanduser().resolve()
