"""Metrics aggregation and Pareto frontier analysis."""

from llm_eval.metrics.engine import (
    TrialInput,
    compute_metrics_by_model,
    compute_metrics_by_track,
    compute_model_metrics,
    compute_pareto_frontier,
    compute_suite_metrics,
)

__all__ = [
    "TrialInput",
    "compute_metrics_by_model",
    "compute_metrics_by_track",
    "compute_model_metrics",
    "compute_pareto_frontier",
    "compute_suite_metrics",
]
