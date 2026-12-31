"""Vercel entrypoint, root redirect, UI, and in-memory demo seed."""

from __future__ import annotations

import importlib.util
import os
from collections.abc import Iterator
from pathlib import Path
from types import ModuleType

import pytest
from fastapi.testclient import TestClient

from job_engine.config import get_settings
from job_engine.paths import repo_root, resolve_repo_path
from job_engine.rag.kb import default_kb_path

REPO_ROOT = Path(__file__).resolve().parents[1]
ENTRYPOINT = REPO_ROOT / "api" / "index.py"


def _load_vercel_entrypoint() -> ModuleType:
    spec = importlib.util.spec_from_file_location("job_engine_vercel_index", ENTRYPOINT)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Unable to load Vercel entrypoint: {ENTRYPOINT}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _repo_files() -> set[Path]:
    files: set[Path] = set()
    for path in REPO_ROOT.rglob("*"):
        if not path.is_file():
            continue
        relative = path.relative_to(REPO_ROOT)
        if relative.parts[0] in {".git", ".venv", ".mypy_cache", ".ruff_cache", ".pytest_cache"}:
            continue
        files.add(relative)
    return files


@pytest.fixture
def vercel_module(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Iterator[ModuleType]:
    monkeypatch.delenv("DATABASE_URL", raising=False)
    monkeypatch.chdir(tmp_path)
    get_settings.cache_clear()
    module = _load_vercel_entrypoint()
    yield module
    get_settings.cache_clear()


def test_api_index_imports_app_cleanly(vercel_module: ModuleType) -> None:
    assert ENTRYPOINT.is_file()
    assert hasattr(vercel_module, "app")
    assert vercel_module.app.title == "Job Search AI Engine"


def test_root_redirects_to_ui(vercel_module: ModuleType) -> None:
    with TestClient(vercel_module.app) as client:
        response = client.get("/", follow_redirects=False)
    assert response.status_code == 307
    assert response.headers["location"] == "/ui"


def test_ui_returns_dashboard(vercel_module: ModuleType) -> None:
    with TestClient(vercel_module.app) as client:
        response = client.get("/ui")
    assert response.status_code == 200
    assert "Load Fictional Demo" in response.text


def test_demo_seed_works_without_database_or_writable_repo_root(
    vercel_module: ModuleType,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    before = _repo_files()
    readonly_root = tmp_path / "readonly-root"
    readonly_root.mkdir()
    readonly_root.chmod(0o555)
    monkeypatch.chdir(readonly_root)
    monkeypatch.delenv("DATABASE_URL", raising=False)

    try:
        with TestClient(vercel_module.app) as client:
            health = client.get("/health")
            docs = client.get("/docs")
            seeded = client.post("/demo/seed")
    finally:
        readonly_root.chmod(0o755)

    assert health.status_code == 200
    assert docs.status_code == 200
    assert seeded.status_code == 200
    payload = seeded.json()
    assert payload["label"] == "FICTIONAL DEMO DATA"
    assert payload["jobs_ingested"] >= 4
    assert payload["sent"] is False
    assert os.environ.get("DATABASE_URL") is None
    assert _repo_files() == before
    assert list(readonly_root.iterdir()) == []


def test_data_paths_resolve_from_outside_the_repo(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("JOB_ENGINE_ROOT", str(REPO_ROOT))
    assert repo_root() == REPO_ROOT
    kb_path = default_kb_path()
    assert kb_path.is_file()
    assert kb_path == resolve_repo_path("data/profile/experience_kb.json")
    assert resolve_repo_path("data/evals/golden_job_postings.jsonl").is_file()
    assert resolve_repo_path("data/evals/redteam_job_postings.jsonl").is_file()
    assert resolve_repo_path("data/research/company_fixtures.json").is_file()
    assert resolve_repo_path("data/fixtures/multimodal").is_dir()
