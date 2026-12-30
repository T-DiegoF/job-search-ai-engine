"""Continuous evaluation monitor that snapshots existing offline quality gates."""

from __future__ import annotations

from job_engine.config import Settings
from job_engine.ops.models import EvalHealth

HYBRID_RERANK_MODE = "hybrid_rerank"


class ContinuousEvalMonitor:
    """Run extraction, retrieval, faithfulness, and red-team gates on demand."""

    def __init__(self, settings: Settings | None = None) -> None:
        self._settings = settings or Settings()
        self._latest: EvalHealth | None = None

    @property
    def latest(self) -> EvalHealth | None:
        return self._latest

    async def snapshot(self) -> EvalHealth:
        """Execute the offline eval suite and store the latest health scores."""
        from job_engine.evals.faithfulness_runner import run_faithfulness_eval
        from job_engine.evals.redteam import run_redteam_eval
        from job_engine.evals.retrieval import run_retrieval_eval
        from job_engine.evals.runner import DEFAULT_EVAL_PROMPT_ID, run_evals

        extraction = await run_evals(
            mode="offline",
            prompt_version=DEFAULT_EVAL_PROMPT_ID,
            settings=self._settings,
        )
        retrieval = await run_retrieval_eval()
        faithfulness = await run_faithfulness_eval(settings=self._settings)
        redteam = await run_redteam_eval(settings=self._settings)
        rerank = next(item for item in retrieval.modes if item.mode == HYBRID_RERANK_MODE)
        redteam_rate = (
            redteam.attacks_blocked / redteam.total_attacks if redteam.total_attacks else 0.0
        )
        healthy = (
            extraction.gate_passed
            and retrieval.hybrid_rerank_beats_keyword
            and faithfulness.gate_passed
            and redteam.gate_passed
        )
        health = EvalHealth(
            extraction_pass_rate=extraction.metrics.schema_validity_rate,
            faithfulness_unsupported_claims=faithfulness.unsupported_claims,
            retrieval_ndcg_at_10=rerank.ndcg_at_10,
            redteam_pass_rate=redteam_rate,
            healthy=healthy,
        )
        self._latest = health
        return health

    def placeholder(self) -> EvalHealth:
        """Return the last snapshot or a conservative unknown-health placeholder."""
        if self._latest is not None:
            return self._latest
        return EvalHealth(
            extraction_pass_rate=0.0,
            faithfulness_unsupported_claims=0,
            retrieval_ndcg_at_10=0.0,
            redteam_pass_rate=0.0,
            healthy=False,
        )
