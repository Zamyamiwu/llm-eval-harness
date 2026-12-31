"""Frequentist statistical metrics: Wilson CI, paired cluster-robust tests, and variance decomposition."""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Literal

from llm_eval.metrics.engine import TrialInput, _unpack_trial
from llm_eval.models import EvalTask

Z_95: float = 1.959963984540054
_FPMIN: float = 1e-300
_EPS: float = 1e-14


def regularized_incomplete_beta(a: float, b: float, x: float) -> float:
    """Compute regularized incomplete beta function I_x(a, b) via Lentz continued fraction."""
    if a <= 0.0 or b <= 0.0 or not math.isfinite(a) or not math.isfinite(b):
        raise ValueError("Beta parameters a and b must be positive finite numbers")
    if math.isnan(x):
        raise ValueError("x cannot be NaN")
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0

    if x > (a + 1.0) / (a + b + 2.0):
        return 1.0 - regularized_incomplete_beta(b, a, 1.0 - x)

    log_bt = (
        math.lgamma(a + b)
        - math.lgamma(a)
        - math.lgamma(b)
        + a * math.log(x)
        + b * math.log(1.0 - x)
    )
    if log_bt < -740.0:
        return 0.0
    bt = math.exp(log_bt)

    qab = a + b
    qap = a + 1.0
    qam = a - 1.0

    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < _FPMIN:
        d = _FPMIN
    d = 1.0 / d
    h = d

    for m in range(1, 251):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < _FPMIN:
            d = _FPMIN
        c = 1.0 + aa / c
        if abs(c) < _FPMIN:
            c = _FPMIN
        d = 1.0 / d
        h *= d * c

        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < _FPMIN:
            d = _FPMIN
        c = 1.0 + aa / c
        if abs(c) < _FPMIN:
            c = _FPMIN
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < _EPS:
            break

    return min(1.0, max(0.0, bt * h / a))


def _two_sided_t_pvalue(t_stat: float, df: int) -> float:
    """Exact two-sided p-value for Student's t-distribution with df >= 1."""
    if df < 1:
        return 1.0
    abs_t = abs(t_stat)
    if abs_t == 0.0:
        return 1.0
    if not math.isfinite(abs_t):
        return 0.0
    x = df / (df + abs_t * abs_t)
    return min(1.0, max(0.0, regularized_incomplete_beta(0.5 * df, 0.5, x)))


def _t_critical_two_sided(df: int, alpha: float = 0.05) -> float:
    """Invert two-sided Student's t survival function via bisection for alpha in (0, 1)."""
    if df < 1:
        return Z_95
    if not (0.0 < alpha < 1.0):
        raise ValueError("alpha must lie strictly in (0, 1)")
    lo = 0.0
    hi = max(20.0, 1.0 / math.sin(0.5 * math.pi * alpha) + 2.0)
    while _two_sided_t_pvalue(hi, df) > alpha:
        hi *= 2.0
    for _ in range(64):
        mid = 0.5 * (lo + hi)
        if _two_sided_t_pvalue(mid, df) > alpha:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def _normal_two_sided_pvalue(z_stat: float) -> float:
    if not math.isfinite(z_stat):
        return 0.0
    return min(1.0, max(0.0, math.erfc(abs(z_stat) / math.sqrt(2.0))))


def wilson_ci(
    successes: int,
    n: int,
    z: float = Z_95,
) -> tuple[float, float]:
    """Compute the Wilson score confidence interval (default 95%) for binomial proportion.

    Handles ``n == 0``, ``successes == 0``, and ``successes == n`` cleanly without
    division-by-zero, IEEE-754 boundary overshoot, or NaN values.
    """
    if isinstance(successes, bool) or isinstance(n, bool):
        raise TypeError("successes and n must be integers, not bool")
    if n < 0:
        raise ValueError(f"n must be >= 0, got {n}")
    if successes < 0 or successes > n:
        raise ValueError(f"successes ({successes}) must satisfy 0 <= successes <= n ({n})")
    if not math.isfinite(z) or z < 0.0:
        raise ValueError(f"z must be a non-negative finite number, got {z}")

    if n == 0:
        return (0.0, 0.0)

    p_hat = successes / n
    z2 = z * z
    denom = 1.0 + z2 / n
    center = (p_hat + z2 / (2.0 * n)) / denom
    radicand = max(0.0, (p_hat * (1.0 - p_hat)) / n + z2 / (4.0 * n * n))
    half_width = (z * math.sqrt(radicand)) / denom

    lo = 0.0 if successes == 0 else max(0.0, min(1.0, center - half_width))
    hi = 1.0 if successes == n else max(0.0, min(1.0, center + half_width))
    if lo > hi:
        lo, hi = hi, lo
    return (lo, hi)


@dataclass(frozen=True)
class PairedClusterResult:
    """Result of paired cluster-robust comparison between two models on shared tasks."""

    mean_diff: float
    se: float
    statistic: float
    p_value: float
    ci_low: float
    ci_high: float
    n_tasks: int
    n_clusters: int
    df: int


def extract_task_cluster_map(tasks: Sequence[EvalTask]) -> dict[str, str]:
    """Extract task_id -> cluster_id mapping using task.metadata['pair_id'] when present."""
    cluster_map: dict[str, str] = {}
    for task in tasks:
        raw_pair = task.metadata.get("pair_id")
        if isinstance(raw_pair, str) and raw_pair.strip():
            cluster_map[task.task_id] = raw_pair.strip()
        else:
            cluster_map[task.task_id] = task.task_id
    return cluster_map


def task_outcomes_from_trials(
    trials: Sequence[TrialInput],
    *,
    model_id: str | None = None,
    use_score: bool = False,
) -> dict[str, list[float]]:
    """Group trial outcomes into ``{task_id: [trial_outcome, ...]}`` ordered by trial_index."""
    by_task_indexed: dict[str, list[tuple[int, float]]] = defaultdict(list)
    for item in trials:
        response, grade, _ = _unpack_trial(item)
        if model_id is not None and response.model_id != model_id:
            continue
        val = float(grade.score) if use_score else (1.0 if grade.passed else 0.0)
        by_task_indexed[response.task_id].append((response.trial_index, val))

    result: dict[str, list[float]] = {}
    for task_id in sorted(by_task_indexed):
        ordered = sorted(by_task_indexed[task_id], key=lambda pair: pair[0])
        result[task_id] = [val for _, val in ordered]
    return result


def paired_cluster_test(
    outcomes_a: Mapping[str, Sequence[float | int | bool]],
    outcomes_b: Mapping[str, Sequence[float | int | bool]],
    *,
    pair_ids: Mapping[str, str] | None = None,
    alpha: float = 0.05,
    distribution: Literal["t", "normal"] = "t",
) -> PairedClusterResult:
    """Compute paired cluster-robust difference (A - B), SE, t/z-statistic, p-value, and CI.

    Aligns shared ``task_id`` entries with non-empty trial lists, averages repeated trials per
    task ($d_i = \\bar{y}_{A,i} - \\bar{y}_{B,i}$), and computes the CR1 finite-sample adjusted
    cluster-robust standard error across clusters defined by ``pair_ids`` (defaulting to
    ``task_id`` when ``pair_ids`` is omitted or has no entry for a task):

    $$\\text{SE}_{\\text{cluster}} = \\sqrt{\\frac{C}{C - 1} \\cdot \\frac{1}{N^2} \\sum_{c=1}^C
    \\left(\\sum_{i \\in I_c} (d_i - \\bar{d})\\right)^2}$$

    When $C = N$ (unclustered tasks), this reduces identically to the standard paired SE
    $s_d / \\sqrt{N}$. Identical outcomes or zero variance across clusters cleanly return
    ``se=0.0``, ``statistic=0.0``, and ``p_value=1.0``.
    """
    if not (0.0 < alpha < 1.0):
        raise ValueError(f"alpha must lie in (0, 1), got {alpha}")

    shared_tasks = sorted(
        tid for tid in (set(outcomes_a) & set(outcomes_b)) if outcomes_a[tid] and outcomes_b[tid]
    )
    n_tasks = len(shared_tasks)
    if n_tasks == 0:
        return PairedClusterResult(
            mean_diff=0.0,
            se=0.0,
            statistic=0.0,
            p_value=1.0,
            ci_low=0.0,
            ci_high=0.0,
            n_tasks=0,
            n_clusters=0,
            df=0,
        )

    diffs: dict[str, float] = {}
    for tid in shared_tasks:
        vals_a = [float(v) for v in outcomes_a[tid]]
        vals_b = [float(v) for v in outcomes_b[tid]]
        if any(not math.isfinite(x) for x in vals_a) or any(not math.isfinite(x) for x in vals_b):
            raise ValueError(f"Non-finite trial outcome encountered for task {tid!r}")
        mean_a = math.fsum(vals_a) / len(vals_a)
        mean_b = math.fsum(vals_b) / len(vals_b)
        diffs[tid] = mean_a - mean_b

    mean_diff = math.fsum(diffs.values()) / n_tasks

    clusters: dict[str, list[float]] = defaultdict(list)
    for tid in shared_tasks:
        raw_cluster = pair_ids.get(tid) if pair_ids is not None else None
        cluster_id = raw_cluster.strip() if isinstance(raw_cluster, str) and raw_cluster.strip() else tid
        clusters[cluster_id].append(diffs[tid] - mean_diff)

    n_clusters = len(clusters)
    df = max(0, n_clusters - 1)
    if n_clusters < 2:
        return PairedClusterResult(
            mean_diff=mean_diff,
            se=0.0,
            statistic=0.0,
            p_value=1.0,
            ci_low=mean_diff,
            ci_high=mean_diff,
            n_tasks=n_tasks,
            n_clusters=n_clusters,
            df=df,
        )

    cluster_sq_sum = math.fsum(math.fsum(resids) ** 2 for resids in clusters.values())
    var_hat = (n_clusters / (n_clusters - 1)) * (cluster_sq_sum / (n_tasks * n_tasks))
    se = math.sqrt(max(0.0, var_hat))

    if se <= 1e-15:
        return PairedClusterResult(
            mean_diff=mean_diff,
            se=0.0,
            statistic=0.0,
            p_value=1.0,
            ci_low=mean_diff,
            ci_high=mean_diff,
            n_tasks=n_tasks,
            n_clusters=n_clusters,
            df=df,
        )

    statistic = mean_diff / se
    if distribution == "normal":
        crit = Z_95 if abs(alpha - 0.05) < 1e-12 else _t_critical_two_sided(100_000, alpha)
        p_value = _normal_two_sided_pvalue(statistic)
    else:
        crit = _t_critical_two_sided(df, alpha)
        p_value = _two_sided_t_pvalue(statistic, df)

    half_width = crit * se
    return PairedClusterResult(
        mean_diff=mean_diff,
        se=se,
        statistic=statistic,
        p_value=p_value,
        ci_low=mean_diff - half_width,
        ci_high=mean_diff + half_width,
        n_tasks=n_tasks,
        n_clusters=n_clusters,
        df=df,
    )


def paired_cluster_test_from_trials(
    trials_a: Sequence[TrialInput],
    trials_b: Sequence[TrialInput],
    *,
    model_a: str | None = None,
    model_b: str | None = None,
    pair_ids: Mapping[str, str] | None = None,
    alpha: float = 0.05,
    distribution: Literal["t", "normal"] = "t",
) -> PairedClusterResult:
    """Convenience wrapper running ``paired_cluster_test`` directly on trial sequences."""
    outcomes_a = task_outcomes_from_trials(trials_a, model_id=model_a)
    outcomes_b = task_outcomes_from_trials(trials_b, model_id=model_b)
    return paired_cluster_test(
        outcomes_a,
        outcomes_b,
        pair_ids=pair_ids,
        alpha=alpha,
        distribution=distribution,
    )


@dataclass(frozen=True)
class VarianceDecomposition:
    """Law of Total Variance decomposition across tasks (X) and repeated trials (Y | X)."""

    data_noise: float
    prediction_noise: float
    total_variance: float
    noise_ratio: float
    n_tasks: int


def variance_decomposition(
    task_trial_outcomes: Mapping[str, Sequence[float]],
) -> VarianceDecomposition:
    """Decompose outcome variance into Data Noise and Prediction Noise via Law of Total Variance.

    - Data Noise: $\\text{Var}_X(\\mathbb{E}[Y \\mid X]) = \\frac{1}{I} \\sum_{i=1}^I (\\bar{y}_i - \\bar{y})^2$
    - Prediction Noise: $\\mathbb{E}_X[\\text{Var}(Y \\mid X)] = \\frac{1}{I} \\sum_{i=1}^I
      \\frac{1}{k_i} \\sum_{t=1}^{k_i} (y_{i,t} - \\bar{y}_i)^2$
    - Total Variance: $\\text{Data Noise} + \\text{Prediction Noise}$
    - Noise Ratio: $\\text{Prediction Noise} / \\text{Total Variance}$ (``0.0`` when total is ``0.0``)

    When $k = 1$ on every task, within-task variance is identically ``0.0``.
    """
    valid_tasks: list[list[float]] = []
    for tid, raw_vals in task_trial_outcomes.items():
        if not raw_vals:
            continue
        vals = [float(v) for v in raw_vals]
        if any(not math.isfinite(x) for x in vals):
            raise ValueError(f"Non-finite trial outcome encountered for task {tid!r}")
        valid_tasks.append(vals)

    n_tasks = len(valid_tasks)
    if n_tasks == 0:
        return VarianceDecomposition(
            data_noise=0.0,
            prediction_noise=0.0,
            total_variance=0.0,
            noise_ratio=0.0,
            n_tasks=0,
        )

    task_means: list[float] = []
    within_vars: list[float] = []
    for vals in valid_tasks:
        k_i = len(vals)
        mean_i = math.fsum(vals) / k_i
        task_means.append(mean_i)
        if k_i <= 1:
            within_vars.append(0.0)
        else:
            within_vars.append(math.fsum((v - mean_i) ** 2 for v in vals) / k_i)

    grand_mean = math.fsum(task_means) / n_tasks
    data_noise = max(0.0, math.fsum((m - grand_mean) ** 2 for m in task_means) / n_tasks)
    prediction_noise = max(0.0, math.fsum(within_vars) / n_tasks)
    total_variance = data_noise + prediction_noise
    noise_ratio = (prediction_noise / total_variance) if total_variance > 0.0 else 0.0

    return VarianceDecomposition(
        data_noise=data_noise,
        prediction_noise=prediction_noise,
        total_variance=total_variance,
        noise_ratio=min(1.0, max(0.0, noise_ratio)),
        n_tasks=n_tasks,
    )
