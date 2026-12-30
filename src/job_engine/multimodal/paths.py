"""Path confinement helpers for multimodal CLI and API file access."""

from __future__ import annotations

import re
from pathlib import Path

from job_engine.multimodal.errors import UnsafePathError

SAFE_NAME_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
_UNSAFE_MARKERS = ("\x00",)


def validate_safe_name(value: str, *, field_name: str = "name") -> str:
    """Return a filesystem-safe identifier or raise `UnsafePathError`."""
    text = value.strip()
    if not SAFE_NAME_PATTERN.fullmatch(text):
        raise UnsafePathError(f"{field_name} must match ^[A-Za-z0-9][A-Za-z0-9._-]{{0,127}}$")
    if ".." in text or "/" in text or "\\" in text:
        raise UnsafePathError(f"{field_name} must not contain path separators or parent segments")
    return text


def resolve_existing_file(path: Path | str) -> Path:
    """Resolve a user-supplied file path and reject empty or NUL-containing values."""
    raw = str(path).strip()
    if not raw:
        raise UnsafePathError("file path must not be empty")
    if any(marker in raw for marker in _UNSAFE_MARKERS):
        raise UnsafePathError("file path contains an unsafe character")
    resolved = Path(raw).expanduser().resolve()
    if not resolved.is_file():
        raise UnsafePathError(f"file not found: {resolved}")
    validate_safe_name(resolved.name, field_name="filename")
    return resolved


def confined_file(base_dir: Path, relative_path: str) -> Path:
    """Resolve `relative_path` under `base_dir` and reject escapes."""
    raw = relative_path.strip()
    if not raw:
        raise UnsafePathError("fixture path must not be empty")
    if any(marker in raw for marker in _UNSAFE_MARKERS):
        raise UnsafePathError("fixture path contains an unsafe character")
    if Path(raw).is_absolute():
        raise UnsafePathError("fixture path must be relative to the fixtures directory")
    base = base_dir.expanduser().resolve()
    target = (base / raw).resolve()
    if not target.is_relative_to(base):
        raise UnsafePathError(f"path {target} escapes base directory {base}")
    if not target.is_file():
        raise UnsafePathError(f"fixture file not found: {target.name}")
    validate_safe_name(target.name, field_name="filename")
    return target


def default_fixture_dir() -> Path:
    """Return the repository multimodal fixture directory."""
    cwd_candidate = Path.cwd() / "data" / "fixtures" / "multimodal"
    if cwd_candidate.is_dir():
        return cwd_candidate.resolve()
    return Path(__file__).resolve().parents[3] / "data" / "fixtures" / "multimodal"


def allowed_cli_roots() -> list[Path]:
    """Directories a CLI ingest path may resolve into."""
    roots = [Path.cwd().resolve(), default_fixture_dir()]
    tests_fixtures = Path.cwd() / "tests" / "fixtures"
    if tests_fixtures.is_dir():
        roots.append(tests_fixtures.resolve())
    return roots


def resolve_cli_input(path: Path | str) -> Path:
    """Resolve a CLI file and require it to stay inside an allowed root."""
    resolved = resolve_existing_file(path)
    for root in allowed_cli_roots():
        if resolved.is_relative_to(root):
            return resolved
    raise UnsafePathError("CLI file path must stay inside the working tree or fixtures directory")
