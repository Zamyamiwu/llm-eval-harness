"""Metrics aggregation, statistical inference, Bayesian estimation, and stability analysis."""

from llm_eval.metrics.bayesian import (
    BayesAtNResult,
    bayes_at_n,
    bayes_at_n_categorical,
    bayes_at_n_from_trials,
    inverse_regularized_incomplete_beta,
    prob_superiority,
)
from llm_eval.metrics.engine import (
    TrialInput,
    compute_metrics_by_model,
    compute_metrics_by_track,
    compute_model_metrics,
    compute_pareto_frontier,
    compute_repair_metrics,
    compute_suite_metrics,
)
from llm_eval.metrics.stability import (
    StabilityMetrics,
    aleatoric_flip_rate,
    compute_stability_metrics,
    extract_trial_answer,
    normalize_extracted_answer,
    systemic_incompetence,
)
from llm_eval.metrics.stats import (
    PairedClusterResult,
    VarianceDecomposition,
    extract_task_cluster_map,
    paired_cluster_test,
    paired_cluster_test_from_trials,
    regularized_incomplete_beta,
    task_outcomes_from_trials,
    variance_decomposition,
    wilson_ci,
)

__all__ = [
    "BayesAtNResult",
    "PairedClusterResult",
    "StabilityMetrics",
    "TrialInput",
    "VarianceDecomposition",
    "aleatoric_flip_rate",
    "bayes_at_n",
    "bayes_at_n_categorical",
    "bayes_at_n_from_trials",
    "compute_metrics_by_model",
    "compute_metrics_by_track",
    "compute_model_metrics",
    "compute_pareto_frontier",
    "compute_repair_metrics",
    "compute_stability_metrics",
    "compute_suite_metrics",
    "extract_task_cluster_map",
    "extract_trial_answer",
    "inverse_regularized_incomplete_beta",
    "normalize_extracted_answer",
    "paired_cluster_test",
    "paired_cluster_test_from_trials",
    "prob_superiority",
    "regularized_incomplete_beta",
    "systemic_incompetence",
    "task_outcomes_from_trials",
    "variance_decomposition",
    "wilson_ci",
]
