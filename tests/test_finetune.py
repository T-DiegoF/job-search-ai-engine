"""Module 12 dataset, classifier, local provider, benchmark, API, and CLI tests."""

from __future__ import annotations

import json
import math
from decimal import Decimal
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient

from job_engine.cli import main
from job_engine.finetune.benchmark import reset_triage_runtime, run_finetune_benchmark
from job_engine.finetune.classifier import JobTriageClassifier
from job_engine.finetune.dataset import prepare_finetune_dataset
from job_engine.finetune.decision import should_fine_tune
from job_engine.finetune.paths import resolve_output_dir
from job_engine.llm.local_provider import OpenModelLocalProvider
from job_engine.llm.models import ChatMessage, LLMRequest
from job_engine.llm.providers.mock import MockLLMProvider
from job_engine.ops.routing import ModelRegistry, ModelRouter
from tests.helpers import make_job


def test_dataset_is_stratified_and_has_zero_hash_leakage() -> None:
    bundle = prepare_finetune_dataset()
    assert bundle.stats.total_examples == 60
    assert bundle.stats.leakage_count == 0
    assert bundle.stats.unique_hashes == 60
    hashes = {
        split: {row.posting_hash for row in bundle.compact[split]}
        for split in ("train", "val", "test")
    }
    assert hashes["train"].isdisjoint(hashes["val"])
    assert hashes["train"].isdisjoint(hashes["test"])
    assert hashes["val"].isdisjoint(hashes["test"])
    for split in bundle.stats.splits:
        assert split.size >= 3
        assert split.label_counts["strong_fit"] >= 1
        assert split.label_counts["review"] >= 1
        assert split.label_counts["reject_hard_filter"] >= 1
        assert split.unique_hashes == split.size
    sft_row = bundle.sft["train"][0]
    assert sft_row.messages[0]["role"] == "system"
    assert sft_row.messages[2]["content"] == sft_row.label


def test_classifier_trains_quantizes_and_round_trips(tmp_path: Path) -> None:
    bundle = prepare_finetune_dataset()
    classifier = JobTriageClassifier()
    classifier.fit(bundle.compact["train"], val_records=bundle.compact["val"])
    train_preds = [classifier.classify_text(row.text).label for row in bundle.compact["train"]]
    train_hits = sum(
        1
        for row, pred in zip(bundle.compact["train"], train_preds, strict=True)
        if row.label == pred
    )
    assert train_hits / len(train_preds) >= 0.85
    report = classifier.quantization_report(bundle.compact["test"])
    assert report.int8_size_kb < report.float32_size_kb
    assert math.isclose(report.prediction_agreement, 1.0, abs_tol=0.15)
    assert report.int8_accuracy + 1e-12 >= report.float32_accuracy - 0.15
    float_path = classifier.save(tmp_path, quantized=False, base_dir=tmp_path)
    classifier.enable_int8()
    int8_path = classifier.save(tmp_path, quantized=True, base_dir=tmp_path)
    loaded_float = JobTriageClassifier.load(float_path)
    loaded_int8 = JobTriageClassifier.load(int8_path)
    sample = bundle.compact["test"][0].text
    assert (
        loaded_float.classify_text(sample).label
        == classifier.classify_text(sample, quantized=False).label
    )
    assert (
        loaded_int8.classify_text(sample).label
        == classifier.classify_text(sample, quantized=True).label
    )
    payload = json.loads(int8_path.read_text(encoding="utf-8"))
    assert payload["quantized"] is True
    assert "int8_weights" in payload


def test_output_dir_rejects_path_escape(tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        resolve_output_dir("/etc")
    resolved = resolve_output_dir(tmp_path, base_dir=tmp_path)
    assert resolved.is_relative_to(tmp_path.resolve())


@pytest.mark.asyncio
async def test_local_provider_maps_ollama_compatible_response() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content.decode())
        assert payload["model"] == "llama-3.2-3b"
        assert str(request.url).endswith("/chat/completions")
        body = {
            "id": "ollama-1",
            "choices": [{"message": {"content": "strong_fit"}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 20, "completion_tokens": 2},
        }
        return httpx.Response(200, json=body)

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    provider = OpenModelLocalProvider(
        base_url="http://localhost:11434/v1",
        model="llama-3.2-3b",
        quantization="Q4_K_M",
        client=client,
        amortized_gpu_usd_per_1k=Decimal("0.40"),
        available_vram_gb=8.0,
    )
    response = await provider.complete(
        LLMRequest(
            model="llama-3.2-3b",
            messages=[ChatMessage(role="user", content="Classify this posting.")],
            task_name="triage",
        )
    )
    estimate = provider.runtime_estimate()
    await client.aclose()
    assert response.content == "strong_fit"
    assert response.estimated_cost_usd == Decimal("0.0004000000")
    assert estimate.quantization == "Q4_K_M"
    assert estimate.estimated_vram_gb < 8.0
    assert estimate.estimated_tokens_per_second > 0


@pytest.mark.asyncio
async def test_local_provider_vllm_zero_token_cost() -> None:
    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "id": "vllm-1",
                "choices": [{"message": {"content": "review"}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 11, "completion_tokens": 1},
            },
        )

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    provider = OpenModelLocalProvider(
        base_url="http://localhost:8000/v1",
        server_kind="vllm",
        quantization="AWQ",
        client=client,
    )
    response = await provider.complete(
        LLMRequest(
            model="qwen2.5-3b",
            messages=[ChatMessage(role="user", content="Classify.")],
        )
    )
    await client.aclose()
    assert response.content == "review"
    assert response.estimated_cost_usd == Decimal("0")


def test_should_fine_tune_decision_rule() -> None:
    keep_prompt = should_fine_tune(
        labeled_examples=12,
        prompt_macro_f1=0.92,
        tuned_macro_f1=0.93,
        prompt_cost_per_1k=Decimal("0.30"),
        tuned_cost_per_1k=Decimal("0"),
        monthly_volume=100,
    )
    assert keep_prompt.should_fine_tune is False
    distill = should_fine_tune(
        labeled_examples=60,
        prompt_macro_f1=0.90,
        tuned_macro_f1=0.88,
        prompt_cost_per_1k=Decimal("0.40"),
        tuned_cost_per_1k=Decimal("0"),
        monthly_volume=3000,
    )
    assert distill.should_fine_tune is True
    unstable = should_fine_tune(
        labeled_examples=80,
        prompt_macro_f1=0.70,
        tuned_macro_f1=0.91,
        prompt_cost_per_1k=Decimal("1.00"),
        tuned_cost_per_1k=Decimal("0"),
        labels_stable=False,
    )
    assert unstable.should_fine_tune is False


@pytest.mark.asyncio
async def test_module_12_done_when_benchmark() -> None:
    reset_triage_runtime()
    report = await run_finetune_benchmark()
    by_name = {row.strategy: row for row in report.strategies}
    prompt = by_name["best_prompt_api"]
    classifier = by_name["small_tuned_classifier"]
    hybrid = by_name["hybrid_cascade"]
    assert report.dataset.leakage_count == 0
    assert classifier.accuracy >= 0.75
    assert classifier.macro_f1 >= 0.70
    assert classifier.reject_recall >= 0.75
    assert classifier.cost_per_1000_usd < prompt.cost_per_1000_usd
    assert classifier.p50_latency_ms < prompt.p50_latency_ms
    assert hybrid.macro_f1 + 1e-12 >= classifier.macro_f1 - 0.05
    assert hybrid.cost_per_1000_usd < prompt.cost_per_1000_usd
    assert report.quantization.int8_size_kb > 0
    assert report.decision.reason


def test_router_uses_local_classifier_for_triage() -> None:
    bundle = prepare_finetune_dataset()
    classifier = JobTriageClassifier()
    classifier.fit(bundle.compact["train"], val_records=bundle.compact["val"])
    classifier.enable_int8()
    router = ModelRouter(ModelRegistry(), primary=MockLLMProvider(latency_ms=0))
    router.attach_triage_classifier(classifier)
    result = router.triage_posting(
        make_job(
            title="Senior Backend Engineer",
            description_raw=(
                "Fully remote LATAM. Intermediate English. Python and FastAPI. 80 employees."
            ),
        )
    )
    assert result is not None
    assert result.label in {"strong_fit", "review", "reject_hard_filter"}
    assert router.triage_local_count + router.triage_escalation_count == 1


def test_finetune_api_classify_and_benchmark(api_client: TestClient) -> None:
    reset_triage_runtime()
    classified = api_client.post(
        "/finetune/classify",
        json={
            "title": "Backend Engineer",
            "description_raw": (
                "Remote LATAM. Intermediate English (B1). Python, FastAPI, Postgres. 60 employees."
            ),
            "location": "Remote, LATAM",
            "company_name": "Andes Labs",
        },
    )
    assert classified.status_code == 200
    body = classified.json()
    assert body["label"] in {"strong_fit", "review", "reject_hard_filter"}
    assert 0.0 <= body["confidence"] <= 1.0
    assert "escalate" in body
    bench = api_client.post("/finetune/benchmark")
    assert bench.status_code == 200
    payload = bench.json()
    assert payload["prompt_id"] == "job_extraction/v2"
    assert len(payload["strategies"]) == 3
    assert payload["dataset"]["leakage_count"] == 0


def test_finetune_cli_commands(capsys: pytest.CaptureFixture[str]) -> None:
    output_dir = Path.cwd() / ".job_engine" / "finetune-cli-test"
    with pytest.raises(SystemExit) as prepared:
        main(
            [
                "prepare-finetune-data",
                "--output-dir",
                str(output_dir),
                "--format",
                "json",
            ]
        )
    assert prepared.value.code == 0
    stats = json.loads(capsys.readouterr().out)
    assert stats["leakage_count"] == 0
    assert (output_dir / "train.sft.jsonl").is_file()
    with pytest.raises(SystemExit) as evaluated:
        main(["eval-finetune", "--format", "markdown"])
    captured = capsys.readouterr()
    assert evaluated.value.code == 0
    assert "small_tuned_classifier" in captured.out
    assert "best_prompt_api" in captured.out
    assert "hybrid_cascade" in captured.out
