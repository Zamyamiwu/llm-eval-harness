"""Recruiter-ready Markdown leaderboard and per-track report generator."""

from __future__ import annotations

from collections.abc import Sequence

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
from llm_eval.models import RunSummary, TrackType, redact_secrets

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
    computed_by_model: dict[str, dict[str, float]] = {}
    computed_by_track: dict[str, dict[TrackType, dict[str, float]]] = {}
    if trials:
        computed_by_model, computed_by_track = compute_suite_metrics(
            trials,
            trials_per_task=summary.trials_per_task,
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


def _fmt_ms(value: float) -> str:
    return f"{value:.1f}"


def _fmt_usd(value: float) -> str:
    return f"${value:.4f}"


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

    lines.extend(
        [
            "",
            "## Statistical, Bayesian & Stability Summary",
            "",
            (
                "| Model | Trials (Pass/Total) | Wilson 95% CI | Bayes@N Mean | "
                "Bayes@N 95% CrI | Systemic Incompetence (I_sys) | Aleatoric Flip (U_flip) |"
            ),
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    if not ranked_models:
        lines.append("| _No models evaluated_ | - | - | - | - | - | - |")
    else:
        variance_rows: list[tuple[str, VarianceDecomposition]] = []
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
                successes = min(n_trials, max(0, round(m["pass_at_1"] * n_trials)))
                w_lo, w_hi = wilson_ci(successes, n_trials)
                full_passes = min(
                    summary.task_count,
                    max(0, round(m["pass_pow_k"] * summary.task_count)),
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
            variance_rows.append((model_id, var_dec))
            lines.append(
                f"| {sanitize_markdown_cell(model_id)} "
                f"| {successes}/{n_trials} "
                f"| [{_fmt_pct(w_lo)}, {_fmt_pct(w_hi)}] "
                f"| {_fmt_pct(bayes_post.mean)} "
                f"| [{_fmt_pct(bayes_post.ci_low)}, {_fmt_pct(bayes_post.ci_high)}] "
                f"| {_fmt_pct(stab.systemic_incompetence)} "
                f"| {_fmt_pct(stab.aleatoric_flip_rate)} |"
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
        for model_id, var_dec in variance_rows:
            lines.append(
                f"| {sanitize_markdown_cell(model_id)} "
                f"| {var_dec.data_noise:.4f} "
                f"| {var_dec.prediction_noise:.4f} "
                f"| {var_dec.total_variance:.4f} "
                f"| {_fmt_pct(var_dec.noise_ratio)} |"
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
        unpacked = [_unpack_trial(item) for item in trials]
        lines.extend(
            [
                "",
                "## Trial Details",
                "",
                "| Task ID | Model | Trial | Track | Status | Score | Reason |",
                "| --- | --- | ---: | --- | --- | ---: | --- |",
            ]
        )
        for response, grade, trial_track in unpacked[:100]:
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
