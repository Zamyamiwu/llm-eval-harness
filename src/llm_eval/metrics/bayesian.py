"""Closed-form Dirichlet-Multinomial Bayes@N estimation and posterior superiority (zero bootstrap)."""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass

from llm_eval.metrics.engine import TrialInput, _unpack_trial
from llm_eval.metrics.stats import regularized_incomplete_beta

# 16-point Gauss-Legendre quadrature nodes and weights on [-1, 1]
_GL16_NODES: tuple[float, ...] = (
    -0.9894009349916499,
    -0.9445750230732326,
    -0.8656312023878318,
    -0.7554044083550030,
    -0.6178762444026438,
    -0.4580167776572274,
    -0.2816035507792589,
    -0.0950125098376374,
    0.0950125098376374,
    0.2816035507792589,
    0.4580167776572274,
    0.6178762444026438,
    0.7554044083550030,
    0.8656312023878318,
    0.9445750230732326,
    0.9894009349916499,
)
_GL16_WEIGHTS: tuple[float, ...] = (
    0.0271524594117541,
    0.0622535239386479,
    0.0951585116824928,
    0.1246289712555339,
    0.1495959888165767,
    0.1691565193950025,
    0.1826034150449236,
    0.1894506104550685,
    0.1894506104550685,
    0.1826034150449236,
    0.1691565193950025,
    0.1495959888165767,
    0.1246289712555339,
    0.0951585116824928,
    0.0622535239386479,
    0.0271524594117541,
)


def inverse_regularized_incomplete_beta(a: float, b: float, prob: float) -> float:
    """Invert regularized incomplete beta function I_x(a, b) = prob via monotone bisection."""
    if a <= 0.0 or b <= 0.0 or not math.isfinite(a) or not math.isfinite(b):
        raise ValueError("Beta parameters a and b must be positive finite numbers")
    if not math.isfinite(prob) or prob < 0.0 or prob > 1.0:
        raise ValueError(f"prob must lie in [0, 1], got {prob}")
    if prob <= 0.0:
        return 0.0
    if prob >= 1.0:
        return 1.0

    lo = 0.0
    hi = 1.0
    for _ in range(64):
        mid = 0.5 * (lo + hi)
        if regularized_incomplete_beta(a, b, mid) < prob:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def _beta_pdf(x: float, a: float, b: float, log_norm: float) -> float:
    if x <= 0.0 or x >= 1.0:
        return 0.0
    log_val = (a - 1.0) * math.log(x) + (b - 1.0) * math.log(1.0 - x) - log_norm
    if log_val < -740.0:
        return 0.0
    return math.exp(log_val)


@dataclass(frozen=True)
class BayesAtNResult:
    """Closed-form Dirichlet-Multinomial Bayes@N posterior summary."""

    mean: float
    variance: float
    ci_low: float
    ci_high: float
    alpha_eff: float
    beta_eff: float
    n_tasks: int
    k_trials: int
    prior_alpha: float
    is_exact_beta: bool


def bayes_at_n_categorical(
    category_counts: Sequence[int],
    category_values: Sequence[float] | None = None,
    *,
    prior_alpha: float = 1.0,
    ci_level: float = 0.95,
) -> BayesAtNResult:
    """Compute closed-form Dirichlet-Multinomial posterior for discrete outcome categories.

    Let categories $m = 1, \\dots, M$ have scores $v_m \\in [0, 1]$, observed task counts
    $n_m \\ge 0$ ($\\sum_m n_m = N$), and symmetric Dirichlet prior parameter $\\alpha_0 > 0$.
    Under posterior $\\mathbf{p} \\mid \\text{Data} \\sim \\text{Dirichlet}(\\alpha'_1, \\dots, \\alpha'_M)$
    with $\\alpha'_m = \\alpha_0 + n_m$ and $A = \\sum_{m=1}^M \\alpha'_m$:

    - Posterior Mean: $\\mu = \\sum_{m=1}^M v_m \\frac{\\alpha'_m}{A}$
    - Posterior Variance: $\\sigma^2 = \\frac{1}{A + 1} \\sum_{m=1}^M \\frac{\\alpha'_m}{A} (v_m - \\mu)^2$
    - Equal-Tailed Credible Interval: exact $\\text{Beta}(\\alpha'_2, \\alpha'_1)$ quantiles when
      $M = 2$ with $v = (0, 1)$, and moment-matched $\\text{Beta}(\\tilde{\\alpha}, \\tilde{\\beta})$
      quantiles with $\\tilde{\\alpha} + \\tilde{\\beta} = \\frac{\\mu(1 - \\mu)}{\\sigma^2} - 1$ for $M > 2$
      (strictly bounded in $[0, 1]$ with zero Monte Carlo / bootstrap sampling).
    """
    if len(category_counts) < 2:
        raise ValueError("category_counts must contain at least 2 outcome categories")
    if not math.isfinite(prior_alpha) or prior_alpha <= 0.0:
        raise ValueError(f"prior_alpha must be > 0, got {prior_alpha}")
    if not math.isfinite(ci_level) or not (0.0 < ci_level < 1.0):
        raise ValueError(f"ci_level must lie strictly in (0, 1), got {ci_level}")

    m_cats = len(category_counts)
    for count in category_counts:
        if isinstance(count, bool) or count < 0:
            raise ValueError(f"All category counts must be non-negative integers, got {count!r}")

    if category_values is None:
        values = [idx / (m_cats - 1) for idx in range(m_cats)]
    else:
        if len(category_values) != m_cats:
            raise ValueError("category_values and category_counts must have identical length")
        values = [float(v) for v in category_values]
        if any(not math.isfinite(v) or v < 0.0 or v > 1.0 for v in values):
            raise ValueError("category_values must be finite numbers in [0, 1]")

    alphas = [prior_alpha + float(c) for c in category_counts]
    total_alpha = math.fsum(alphas)
    weights = [a / total_alpha for a in alphas]

    mean = math.fsum(v * w for v, w in zip(values, weights, strict=True))
    mean = min(1.0, max(0.0, mean))
    variance = math.fsum(w * ((v - mean) ** 2) for v, w in zip(values, weights, strict=True)) / (
        total_alpha + 1.0
    )
    variance = max(0.0, variance)

    n_tasks = sum(category_counts)
    k_trials = m_cats - 1

    is_binary_unit = m_cats == 2 and abs(values[0]) < 1e-15 and abs(values[1] - 1.0) < 1e-15
    if is_binary_unit:
        alpha_eff = alphas[1]
        beta_eff = alphas[0]
    elif variance <= 1e-18 or mean <= 1e-15 or mean >= 1.0 - 1e-15:
        return BayesAtNResult(
            mean=mean,
            variance=variance,
            ci_low=mean,
            ci_high=mean,
            alpha_eff=max(1e-6, mean * total_alpha),
            beta_eff=max(1e-6, (1.0 - mean) * total_alpha),
            n_tasks=n_tasks,
            k_trials=k_trials,
            prior_alpha=prior_alpha,
            is_exact_beta=False,
        )
    else:
        nu_eff = max(1e-6, (mean * (1.0 - mean)) / variance - 1.0)
        alpha_eff = max(1e-6, mean * nu_eff)
        beta_eff = max(1e-6, (1.0 - mean) * nu_eff)

    tail = 0.5 * (1.0 - ci_level)
    ci_low = inverse_regularized_incomplete_beta(alpha_eff, beta_eff, tail)
    ci_high = inverse_regularized_incomplete_beta(alpha_eff, beta_eff, 1.0 - tail)
    if ci_low > ci_high:
        ci_low, ci_high = ci_high, ci_low

    return BayesAtNResult(
        mean=mean,
        variance=variance,
        ci_low=ci_low,
        ci_high=ci_high,
        alpha_eff=alpha_eff,
        beta_eff=beta_eff,
        n_tasks=n_tasks,
        k_trials=k_trials,
        prior_alpha=prior_alpha,
        is_exact_beta=is_binary_unit,
    )


def bayes_at_n(
    task_pass_counts: Sequence[int],
    k: int = 1,
    *,
    prior_alpha: float = 1.0,
    ci_level: float = 0.95,
) -> BayesAtNResult:
    """Compute closed-form Dirichlet-Multinomial ``Bayes@N`` from per-task pass counts out of ``k``.

    Each element $c_i \\in \\{0, 1, \\dots, k\\}$ of ``task_pass_counts`` records how many of the
    $k$ repeated trials passed on task $i$, mapping to category value $v_m = m / k$ for
    $m \\in \\{0, \\dots, k\\}$ with symmetric Dirichlet prior $\\alpha_0 = \\text{prior\\_alpha}$.
    """
    if isinstance(k, bool) or k < 1:
        raise ValueError(f"k must be an integer >= 1, got {k!r}")

    category_counts = [0] * (k + 1)
    for pass_count in task_pass_counts:
        if isinstance(pass_count, bool) or pass_count < 0 or pass_count > k:
            raise ValueError(
                f"Each task pass count must be an integer in [0, {k}], got {pass_count!r}"
            )
        category_counts[pass_count] += 1

    return bayes_at_n_categorical(
        category_counts,
        prior_alpha=prior_alpha,
        ci_level=ci_level,
    )


def bayes_at_n_from_trials(
    trials: Sequence[TrialInput],
    *,
    model_id: str | None = None,
    trials_per_task: int | None = None,
    prior_alpha: float = 1.0,
    ci_level: float = 0.95,
) -> BayesAtNResult:
    """Compute closed-form ``Bayes@N`` directly from ``TrialRecord`` or tuple trial sequences."""
    if trials_per_task is not None and (isinstance(trials_per_task, bool) or trials_per_task < 1):
        raise ValueError("trials_per_task must be >= 1")

    by_task: dict[str, list[bool]] = defaultdict(list)
    for item in trials:
        response, grade, _ = _unpack_trial(item)
        if model_id is not None and response.model_id != model_id:
            continue
        by_task[response.task_id].append(grade.passed)

    if not by_task:
        effective_k = trials_per_task if trials_per_task is not None else 1
        return bayes_at_n([], k=effective_k, prior_alpha=prior_alpha, ci_level=ci_level)

    observed_max_k = max(len(outcomes) for outcomes in by_task.values())
    effective_k = trials_per_task if trials_per_task is not None else max(1, observed_max_k)

    pass_counts: list[int] = []
    for task_id in sorted(by_task):
        outcomes = by_task[task_id]
        if len(outcomes) == effective_k:
            pass_counts.append(sum(1 for ok in outcomes if ok))
        else:
            emp_rate = sum(1.0 for ok in outcomes if ok) / len(outcomes)
            scaled = min(effective_k, max(0, round(emp_rate * effective_k)))
            pass_counts.append(scaled)

    return bayes_at_n(
        pass_counts,
        k=effective_k,
        prior_alpha=prior_alpha,
        ci_level=ci_level,
    )


def _integrate_beta_exceedance(a1: float, b1: float, a2: float, b2: float) -> float:
    """Compute $\\int_0^1 f_{\\text{Beta}}(x; a_1, b_1) I_x(a_2, b_2) \\, dx$ via composite GL16."""
    mu1 = a1 / (a1 + b1)
    sd1 = math.sqrt((a1 * b1) / (((a1 + b1) ** 2) * (a1 + b1 + 1.0)))

    lo = 0.0 if (a1 <= 25.0 or mu1 - 12.0 * sd1 <= 0.0) else (mu1 - 12.0 * sd1)
    hi = 1.0 if (b1 <= 25.0 or mu1 + 12.0 * sd1 >= 1.0) else (mu1 + 12.0 * sd1)
    if hi <= lo:
        return 1.0 if mu1 > (a2 / (a2 + b2)) else 0.0

    log_norm1 = math.lgamma(a1) + math.lgamma(b1) - math.lgamma(a1 + b1)
    n_panels = 16
    panel_width = (hi - lo) / n_panels
    half_panel = 0.5 * panel_width

    total = 0.0
    for p_idx in range(n_panels):
        mid = lo + (p_idx + 0.5) * panel_width
        panel_sum = 0.0
        for node, weight in zip(_GL16_NODES, _GL16_WEIGHTS, strict=True):
            x = mid + half_panel * node
            pdf1 = _beta_pdf(x, a1, b1, log_norm1)
            if pdf1 > 0.0:
                cdf2 = regularized_incomplete_beta(a2, b2, x)
                panel_sum += weight * pdf1 * cdf2
        total += half_panel * panel_sum

    return min(1.0, max(0.0, total))


def prob_superiority(
    model_a: BayesAtNResult | Sequence[int],
    model_b: BayesAtNResult | Sequence[int],
    *,
    k: int = 1,
    prior_alpha: float = 1.0,
) -> float:
    """Compute Posterior Probability of Superiority $P(\\theta_A > \\theta_B \\mid \\text{Data})$.

    Exact formula (zero bootstrapping):
    Given independent Dirichlet-Multinomial ``Bayes@N`` posteriors represented via exact ($k=1$)
    or moment-matched ($k>1$) Beta distributions $\\theta_A \\sim \\text{Beta}(\\tilde{\\alpha}_A, \\tilde{\\beta}_A)$
    and $\\theta_B \\sim \\text{Beta}(\\tilde{\\alpha}_B, \\tilde{\\beta}_B)$, computes the 1D quadrature integral:

    $$P(\\theta_A > \\theta_B \\mid \\text{Data}) = \\int_0^1 f_{\\text{Beta}}(x; \\tilde{\\alpha}_A, \\tilde{\\beta}_A)
    \\, I_x(\\tilde{\\alpha}_B, \\tilde{\\beta}_B) \\, dx$$

    using 16-panel 16-point composite Gauss-Legendre quadrature (symmetrized against
    $P(\\theta_B > \\theta_A)$ so $P(\\theta_A > \\theta_B) + P(\\theta_B > \\theta_A) = 1$ and identical
    posteriors yield ``0.5``), with closed-form normal fallback when both effective sample sizes
    exceed $10^5$.
    """
    post_a = (
        model_a
        if isinstance(model_a, BayesAtNResult)
        else bayes_at_n(model_a, k=k, prior_alpha=prior_alpha)
    )
    post_b = (
        model_b
        if isinstance(model_b, BayesAtNResult)
        else bayes_at_n(model_b, k=k, prior_alpha=prior_alpha)
    )

    a1, b1 = post_a.alpha_eff, post_a.beta_eff
    a2, b2 = post_b.alpha_eff, post_b.beta_eff

    if abs(a1 - a2) <= 1e-12 and abs(b1 - b2) <= 1e-12:
        return 0.5

    if (a1 + b1) > 100_000.0 and (a2 + b2) > 100_000.0:
        denom = math.sqrt(max(1e-30, post_a.variance + post_b.variance))
        z = (post_a.mean - post_b.mean) / denom
        return min(1.0, max(0.0, 0.5 * math.erfc(-z / math.sqrt(2.0))))

    p_ab = _integrate_beta_exceedance(a1, b1, a2, b2)
    p_ba = _integrate_beta_exceedance(a2, b2, a1, b1)
    norm = p_ab + p_ba
    if norm > 0.0:
        return min(1.0, max(0.0, p_ab / norm))

    if post_a.mean > post_b.mean:
        return 1.0
    if post_a.mean < post_b.mean:
        return 0.0
    return 0.5
