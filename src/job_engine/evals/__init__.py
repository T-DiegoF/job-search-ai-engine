"""Module 3 evaluations: golden dataset, checks, judge, calibration, and CI gate."""

from job_engine.evals.models import EvalRunResult
from job_engine.evals.runner import run_evals

__all__ = ["EvalRunResult", "run_evals"]
