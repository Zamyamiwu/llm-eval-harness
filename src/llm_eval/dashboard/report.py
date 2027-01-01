"""Recruiter-ready Markdown leaderboard and per-track report generator."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from llm_eval.metrics.bayesian import bayes_at_n, bayes_at_n_from_trials
from llm_eval.metrics.engine import (
    TrialInput,
    _unpack_trial,
    compute_pareto_frontier,
    compute_suite_metrics,
)
from llm_eval.metrics.stability import StabilityMetrics, compute_stability_metrics
from llm_eval.metrics.stats import (
    VarianceDecomposition,
    task_outcomes_from_trials,
    variance_decomposition,
    wilson_ci,
)
from llm_eval.models import RunSummary, TrackType, TrialRecord, redact_secrets

_TRACK_LABELS: dict[TrackType, str] = {
    "math_stats": "Math & Stats",
    "systems_code": "Systems Code",
    "long_context": "Long Context",
    "abstention": "Abstention & Safety",
}

_TRACK_ORDER: tuple[TrackType, ...] = (
    "math_stats",
    "systems_code",
    "long_context",
    "abstention",
)


def sanitize_markdown_cell(value: object) -> str:
    """Sanitize untrusted text for safe inclusion inside a Markdown table cell."""
    text = redact_secrets(str(value))
    normalized = (
        text.replace("\r\n", " ")
        .replace("\r", " ")
        .replace("\n", " ")
        .replace("\t", " ")
    )
    escaped = normalized.replace("\\", "\\\\").replace("|", "\\|")
    return " ".join(escaped.split()) if escaped.strip() else escaped.strip()


def _enrich_metric_entry(
    raw: dict[str, float],
    *,
    trials_per_task: int,
    fallback_trial_count: int,
) -> dict[str, float]:
    merged = dict(raw)
    merged.setdefault("pass_at_1", 0.0)
    merged.setdefault("pass_pow_k", merged["pass_at_1"])
    merged.setdefault("trials_per_task", float(trials_per_task))
    merged.setdefault("mean_score", merged["pass_at_1"])
    merged.setdefault("error_rate", 0.0)
    merged.setdefault("latency_p50_ms", 0.0)
    merged.setdefault("latency_p95_ms", 0.0)
    merged.setdefault("ttft_p50_ms", 0.0)
    merged.setdefault("ttft_p95_ms", 0.0)
    merged.setdefault("avg_ttft_ms", merged["ttft_p50_ms"])
    merged.setdefault("total_usd_cost", 0.0)
    if "cost_per_100_runs_usd" not in merged:
        if fallback_trial_count > 0:
            merged["cost_per_100_runs_usd"] = (
                merged["total_usd_cost"] / fallback_trial_count
            ) * 100.0
        else:
            merged["cost_per_100_runs_usd"] = merged["total_usd_cost"] * 100.0
    return merged


def resolve_effective_metrics(
    summary: RunSummary,
    trials: Sequence[TrialInput],
) -> tuple[dict[str, dict[str, float]], dict[str, dict[TrackType, dict[str, float]]]]:
    """Combine RunSummary metrics with trial-derived metrics when trials are available."""
    summary_has_repair = any(
        "pass_at_1_repair" in mv or "delta_repair" in mv
        for mv in summary.metrics_by_model.values()
    )
    trials_have_repair = any(
        isinstance(item, TrialRecord) and item.repair_attempted for item in trials
    )
    suite_has_repair = summary_has_repair or trials_have_repair

    computed_by_model: dict[str, dict[str, float]] = {}
    computed_by_track: dict[str, dict[TrackType, dict[str, float]]] = {}
    if trials:
        computed_by_model, computed_by_track = compute_suite_metrics(
            trials,
            trials_per_task=summary.trials_per_task,
            include_repair=True if suite_has_repair else None,
        )

    all_models: list[str] = []
    for candidate in (
        *summary.models,
        *summary.metrics_by_model.keys(),
        *computed_by_model.keys(),
    ):
        if candidate not in all_models:
            all_models.append(candidate)

    fallback_trials = summary.task_count * summary.trials_per_task
    effective_by_model: dict[str, dict[str, float]] = {}
    for model_id in all_models:
        combined = {
            **computed_by_model.get(model_id, {}),
            **summary.metrics_by_model.get(model_id, {}),
        }
        effective_by_model[model_id] = _enrich_metric_entry(
            combined,
            trials_per_task=summary.trials_per_task,
            fallback_trial_count=fallback_trials,
        )

    effective_by_track: dict[str, dict[TrackType, dict[str, float]]] = {}
    track_models = set(computed_by_track.keys()) | set(summary.metrics_by_track.keys())
    for model_id in all_models:
        if model_id not in track_models:
            continue
        comp_tracks = computed_by_track.get(model_id, {})
        sum_tracks = summary.metrics_by_track.get(model_id, {})
        merged_tracks: dict[TrackType, dict[str, float]] = {}
        for track in _TRACK_ORDER:
            if track in comp_tracks or track in sum_tracks:
                raw_track = {**comp_tracks.get(track, {}), **sum_tracks.get(track, {})}
                merged_tracks[track] = _enrich_metric_entry(
                    raw_track,
                    trials_per_task=summary.trials_per_task,
                    fallback_trial_count=0,
                )
        if merged_tracks:
            effective_by_track[model_id] = merged_tracks

    return (effective_by_model, effective_by_track)


def _fmt_pct(value: float) -> str:
    return f"{value * 100.0:.1f}%"


def _fmt_pp_delta(value: float) -> str:
    diff_pp = value * 100.0
    sign = "+" if diff_pp >= 0.0 else ""
    return f"{sign}{diff_pp:.1f}pp"


def _fmt_ms(value: float) -> str:
    return f"{value:.1f}"


def _fmt_usd(value: float) -> str:
    return f"${value:.4f}"


@dataclass(frozen=True)
class Wave5AModelSummary:
    """Aggregated Wave 5A statistical, Bayesian, stability, variance, and repair metrics."""

    model_id: str
    trials_passed: int
    trials_total: int
    wilson_low: float
    wilson_high: float
    bayes_mean: float
    bayes_low: float
    bayes_high: float
    systemic_incompetence: float
    aleatoric_flip_rate: float
    data_noise: float
    prediction_noise: float
    total_variance: float
    noise_ratio: float
    has_repair: bool
    pass_at_1_repair: float | None
    delta_repair: float | None


def compute_wave5a_summaries(
    summary: RunSummary,
    trials: Sequence[TrialInput],
    effective_by_model: Mapping[str, Mapping[str, float]],
    ranked_models: Sequence[str],
) -> dict[str, Wave5AModelSummary]:
    """Compute per-model Wave 5A statistical, Bayesian, stability, variance, and repair stats."""
    k = summary.trials_per_task
    suite_has_repair = any(
        "pass_at_1_repair" in mv or "delta_repair" in mv
        for mv in effective_by_model.values()
    ) or any(isinstance(item, TrialRecord) and item.repair_attempted for item in trials)

    results: dict[str, Wave5AModelSummary] = {}
    for model_id in ranked_models:
        m = effective_by_model[model_id]
        model_trials = [
            item for item in trials if _unpack_trial(item)[0].model_id == model_id
        ]
        if model_trials:
            n_trials = len(model_trials)
            successes = sum(1 for item in model_trials if _unpack_trial(item)[1].passed)
            w_lo, w_hi = wilson_ci(successes, n_trials)
            bayes_post = bayes_at_n_from_trials(model_trials, trials_per_task=k)
            stab = compute_stability_metrics(model_trials)
            var_dec = variance_decomposition(task_outcomes_from_trials(model_trials))
        else:
            n_trials = max(0, summary.task_count * k)
            successes = min(n_trials, max(0, round(float(m["pass_at_1"]) * n_trials)))
            w_lo, w_hi = wilson_ci(successes, n_trials)
            full_passes = min(
                summary.task_count,
                max(0, round(float(m["pass_pow_k"]) * summary.task_count)),
            )
            synth_counts = [k] * full_passes + [0] * max(0, summary.task_count - full_passes)
            bayes_post = bayes_at_n(synth_counts, k=k)
            stab = StabilityMetrics(
                systemic_incompetence=0.0,
                aleatoric_flip_rate=0.0,
                n_tasks=summary.task_count,
            )
            var_dec = VarianceDecomposition(
                data_noise=0.0,
                prediction_noise=0.0,
                total_variance=0.0,
                noise_ratio=0.0,
                n_tasks=summary.task_count,
            )

        pass_at_1_val = float(m["pass_at_1"])
        if "pass_at_1_repair" in m:
            has_repair = True
            raw_p1_rep = float(m["pass_at_1_repair"])
            p1_rep: float | None = raw_p1_rep
            d_rep: float | None = float(m.get("delta_repair", raw_p1_rep - pass_at_1_val))
        elif suite_has_repair:
            has_repair = True
            p1_rep = pass_at_1_val
            d_rep = 0.0
        else:
            has_repair = False
            p1_rep = None
            d_rep = None

        results[model_id] = Wave5AModelSummary(
            model_id=model_id,
            trials_passed=successes,
            trials_total=n_trials,
            wilson_low=w_lo,
            wilson_high=w_hi,
            bayes_mean=bayes_post.mean,
            bayes_low=bayes_post.ci_low,
            bayes_high=bayes_post.ci_high,
            systemic_incompetence=stab.systemic_incompetence,
            aleatoric_flip_rate=stab.aleatoric_flip_rate,
            data_noise=var_dec.data_noise,
            prediction_noise=var_dec.prediction_noise,
            total_variance=var_dec.total_variance,
            noise_ratio=var_dec.noise_ratio,
            has_repair=has_repair,
            pass_at_1_repair=p1_rep,
            delta_repair=d_rep,
        )
    return results


def generate_markdown_report(
    summary: RunSummary,
    trials: Sequence[TrialInput] = (),
) -> str:
    """Generate a sanitized Markdown evaluation leaderboard and per-track report."""
    effective_by_model, effective_by_track = resolve_effective_metrics(summary, trials)
    pareto_set = set(compute_pareto_frontier(effective_by_model))

    ranked_models = sorted(
        effective_by_model.keys(),
        key=lambda m: (
            -effective_by_model[m]["pass_pow_k"],
            -effective_by_model[m]["pass_at_1"],
            effective_by_model[m]["cost_per_100_runs_usd"],
            m,
        ),
    )

    k = summary.trials_per_task
    suite_label = sanitize_markdown_cell(summary.suite_name or "default")
    run_id_cell = sanitize_markdown_cell(summary.run_id)
    commit_cell = sanitize_markdown_cell(summary.git_commit)
    hash_cell = sanitize_markdown_cell(summary.suite_hash)
    created_cell = sanitize_markdown_cell(summary.created_at_utc.isoformat())

    lines: list[str] = [
        f"# LLM Evaluation Report — {suite_label}",
        "",
        "| Property | Value |",
        "| --- | --- |",
        f"| Run ID | `{run_id_cell}` |",
        f"| Suite | `{suite_label}` (`{hash_cell}`) |",
        f"| Git Commit | `{commit_cell}` |",
        f"| Created (UTC) | `{created_cell}` |",
        f"| Tasks | {summary.task_count} |",
        f"| Trials / Task (k) | {k} |",
        f"| Temperature | {summary.temperature:.2f} |",
        "",
        "## Overall Leaderboard",
        "",
        (
            f"| Rank | Model | Pareto | pass@1 | pass^{k} | Latency p50 (ms) | "
            "Latency p95 (ms) | Avg TTFT (ms) | Total Cost | Cost / 100 Runs |"
        ),
        "| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]

    if not ranked_models:
        lines.append("| - | _No models evaluated_ | - | - | - | - | - | - | - | - |")
    else:
        for idx, model_id in enumerate(ranked_models, start=1):
            m = effective_by_model[model_id]
            badge = "★ Pareto Optimal" if model_id in pareto_set else "—"
            lines.append(
                f"| {idx} "
                f"| {sanitize_markdown_cell(model_id)} "
                f"| {badge} "
                f"| {_fmt_pct(m['pass_at_1'])} "
                f"| {_fmt_pct(m['pass_pow_k'])} "
                f"| {_fmt_ms(m['latency_p50_ms'])} "
                f"| {_fmt_ms(m['latency_p95_ms'])} "
                f"| {_fmt_ms(m['avg_ttft_ms'])} "
                f"| {_fmt_usd(m['total_usd_cost'])} "
                f"| {_fmt_usd(m['cost_per_100_runs_usd'])} |"
            )

    wave5a_by_model = compute_wave5a_summaries(
        summary,
        trials,
        effective_by_model,
        ranked_models,
    )

    lines.extend(
        [
            "",
            "## Statistical, Bayesian & Stability Summary",
            "",
            (
                "| Model | Trials (Pass/Total) | Wilson 95% CI | Bayes@N Mean | "
                "Bayes@N 95% CrI | Systemic Incompetence (I_sys) | Aleatoric Flip (U_flip) | "
                "pass@1_repair | Δ_repair |"
            ),
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    if not ranked_models:
        lines.append("| _No models evaluated_ | - | - | - | - | - | - | - | - |")
    else:
        for model_id in ranked_models:
            w5 = wave5a_by_model[model_id]
            rep_cell = (
                _fmt_pct(w5.pass_at_1_repair)
                if w5.has_repair and w5.pass_at_1_repair is not None
                else "—"
            )
            delta_cell = (
                _fmt_pp_delta(w5.delta_repair)
                if w5.has_repair and w5.delta_repair is not None
                else "—"
            )
            lines.append(
                f"| {sanitize_markdown_cell(model_id)} "
                f"| {w5.trials_passed}/{w5.trials_total} "
                f"| [{_fmt_pct(w5.wilson_low)}, {_fmt_pct(w5.wilson_high)}] "
                f"| {_fmt_pct(w5.bayes_mean)} "
                f"| [{_fmt_pct(w5.bayes_low)}, {_fmt_pct(w5.bayes_high)}] "
                f"| {_fmt_pct(w5.systemic_incompetence)} "
                f"| {_fmt_pct(w5.aleatoric_flip_rate)} "
                f"| {rep_cell} "
                f"| {delta_cell} |"
            )

    lines.extend(
        [
            "",
            "## Variance Decomposition (Data vs. Prediction Noise)",
            "",
            (
                "| Model | Data Noise Var_X(E[Y\\|X]) | Prediction Noise E_X[Var(Y\\|X)] | "
                "Total Variance | Prediction Noise Ratio |"
            ),
            "| --- | ---: | ---: | ---: | ---: |",
        ]
    )
    if not ranked_models:
        lines.append("| _No models evaluated_ | - | - | - | - |")
    else:
        for model_id in ranked_models:
            w5 = wave5a_by_model[model_id]
            lines.append(
                f"| {sanitize_markdown_cell(model_id)} "
                f"| {w5.data_noise:.4f} "
                f"| {w5.prediction_noise:.4f} "
                f"| {w5.total_variance:.4f} "
                f"| {_fmt_pct(w5.noise_ratio)} |"
            )

    lines.extend(["", "## Per-Track Breakdown", ""])
    if not effective_by_track:
        lines.append("_No per-track breakdown available._")
    else:
        lines.extend(
            [
                (
                    f"| Model | Track | pass@1 | pass^{k} | Mean Score | "
                    "Latency p50 (ms) | Cost / 100 Runs |"
                ),
                "| --- | --- | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for model_id in ranked_models:
            track_metrics = effective_by_track.get(model_id, {})
            for track in _TRACK_ORDER:
                if track not in track_metrics:
                    continue
                tm = track_metrics[track]
                track_label = sanitize_markdown_cell(_TRACK_LABELS.get(track, track))
                lines.append(
                    f"| {sanitize_markdown_cell(model_id)} "
                    f"| {track_label} "
                    f"| {_fmt_pct(tm['pass_at_1'])} "
                    f"| {_fmt_pct(tm['pass_pow_k'])} "
                    f"| {tm['mean_score']:.3f} "
                    f"| {_fmt_ms(tm['latency_p50_ms'])} "
                    f"| {_fmt_usd(tm['cost_per_100_runs_usd'])} |"
                )

    if trials:
        lines.extend(
            [
                "",
                "## Trial Details",
                "",
                "| Task ID | Model | Trial | Track | Status | Score | Reason |",
                "| --- | --- | ---: | --- | --- | ---: | --- |",
            ]
        )
        for item in trials[:100]:
            response, grade, trial_track = _unpack_trial(item)
            if isinstance(item, TrialRecord) and item.repair_attempted:
                status = (
                    "FAIL -> PASS (repaired)"
                    if item.repair_passed
                    else "FAIL (repair failed)"
                )
            else:
                status = "PASS" if grade.passed else "FAIL"
            track_cell = sanitize_markdown_cell(trial_track or "—")
            lines.append(
                f"| {sanitize_markdown_cell(response.task_id)} "
                f"| {sanitize_markdown_cell(response.model_id)} "
                f"| {response.trial_index} "
                f"| {track_cell} "
                f"| {status} "
                f"| {grade.score:.2f} "
                f"| {sanitize_markdown_cell(grade.reason)} |"
            )

    lines.append("")
    return "\n".join(lines)
