"""Markdown and JSON reports for the Module 4 retrieval benchmark."""

from __future__ import annotations

from job_engine.evals.retrieval import RetrievalEvalResult

_HEADER = (
    "| Mode | recall@5 | recall@10 | nDCG@5 | nDCG@10 | MRR |\n"
    "| --- | --- | --- | --- | --- | --- |"
)


def render_retrieval_markdown(result: RetrievalEvalResult) -> str:
    """Render a portfolio-ready retrieval comparison table."""
    lines = [
        "# Retrieval eval — hybrid vs keyword",
        "",
        f"- Query: `{result.query}`",
        f"- Dataset size: {result.dataset_size}",
        f"- Relevant postings (grade >= 2): {result.relevant_count}",
        f"- Hybrid beats keyword: {'YES' if result.hybrid_beats_keyword else 'NO'}",
        (f"- Hybrid+rerank beats keyword: {'YES' if result.hybrid_rerank_beats_keyword else 'NO'}"),
        "",
        _HEADER,
    ]
    for metrics in result.modes:
        lines.append(
            f"| {metrics.mode} | {metrics.recall_at_5:.3f} | {metrics.recall_at_10:.3f} | "
            f"{metrics.ndcg_at_5:.3f} | {metrics.ndcg_at_10:.3f} | {metrics.mrr:.3f} |"
        )
    return "\n".join(lines) + "\n"
