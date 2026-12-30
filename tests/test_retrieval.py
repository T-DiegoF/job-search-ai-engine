"""Retrieval metric math and the Module 4 hybrid-versus-keyword done-when gate."""

from __future__ import annotations

import math

import pytest

from job_engine.cli import main
from job_engine.evals.retrieval import (
    hybrid_outperforms_keyword,
    load_retrieval_benchmark,
    mean_reciprocal_rank,
    metrics_for_ranking,
    ndcg_at_k,
    recall_at_k,
    run_retrieval_eval,
)


def test_recall_mrr_and_ndcg_math() -> None:
    ranked = ["a", "b", "c", "d"]
    relevant = {"b", "d"}
    grades = {"a": 0, "b": 3, "c": 1, "d": 2}
    assert math.isclose(recall_at_k(ranked, relevant, 2), 0.5)
    assert math.isclose(recall_at_k(ranked, relevant, 4), 1.0)
    assert math.isclose(mean_reciprocal_rank(ranked, relevant), 0.5)
    ideal = ndcg_at_k(["b", "d", "c", "a"], grades, 4)
    actual = ndcg_at_k(ranked, grades, 4)
    assert math.isclose(ideal, 1.0)
    assert actual < ideal
    metrics = metrics_for_ranking("hybrid", ranked, grades)
    assert math.isclose(metrics.recall_at_5, 1.0)


def test_retrieval_benchmark_contains_semantic_and_keyword_traps() -> None:
    benchmark = load_retrieval_benchmark()
    assert len(benchmark.judgments) >= 20
    tags = {tag for item in benchmark.judgments for tag in item.tags}
    assert "semantic" in tags
    assert "keyword_trap" in tags
    assert "bilingual" in tags
    grades = {item.relevance for item in benchmark.judgments}
    assert grades <= {0, 1, 2, 3}


async def test_hybrid_and_rerank_beat_keyword_on_labeled_benchmark() -> None:
    result = await run_retrieval_eval()
    by_mode = {item.mode: item for item in result.modes}
    assert result.hybrid_beats_keyword is True
    assert result.hybrid_rerank_beats_keyword is True
    assert hybrid_outperforms_keyword(by_mode["hybrid"], by_mode["keyword"])
    assert hybrid_outperforms_keyword(by_mode["hybrid_rerank"], by_mode["keyword"])
    keyword = by_mode["keyword"]
    reranked = by_mode["hybrid_rerank"]
    recall_gain = reranked.recall_at_10 > keyword.recall_at_10 and not math.isclose(
        reranked.recall_at_10, keyword.recall_at_10
    )
    ndcg_gain = reranked.ndcg_at_10 > keyword.ndcg_at_10 and not math.isclose(
        reranked.ndcg_at_10, keyword.ndcg_at_10
    )
    assert recall_gain
    assert ndcg_gain


def test_cli_eval_retrieval_exits_zero(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exc_info:
        main(["eval-retrieval", "--format", "markdown"])
    assert exc_info.value.code == 0
    output = capsys.readouterr().out
    assert "hybrid_rerank" in output
    assert "Hybrid+rerank beats keyword: YES" in output
