"""Per-model, per-track, and Pareto-frontier metrics engine."""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Mapping, Sequence

from llm_eval.models import (
    GradeResult,
    ModelResponse,
    TrackType,
    TrialRecord,
)

type TrialInput = TrialRecord | tuple[ModelResponse, GradeResult]

_TRACK_ORDER: tuple[TrackType, ...] = (
    "math_stats",
    "systems_code",
    "long_context",
    "abstention",
)


def _unpack_trial(item: TrialInput) -> tuple[ModelResponse, GradeResult, TrackType | None]:
    if isinstance(item, TrialRecord):
        track = item.track if item.track is not None else item.grade.track
        return (item.response, item.grade, track)
    response, grade = item
    if (
        response.task_id != grade.task_id
        or response.model_id != grade.model_id
        or response.trial_index != grade.trial_index
    ):
        raise ValueError("ModelResponse and GradeResult task/model/trial keys must match")
    return (response, grade, grade.track)


def _has_repair_attempt(item: TrialInput) -> bool:
    return isinstance(item, TrialRecord) and item.repair_attempted


def _passed_initial_or_repair(item: TrialInput) -> bool:
    if isinstance(item, TrialRecord):
        return bool(item.grade.passed or (item.repair_attempted and item.repair_passed is True))
    _, grade = item
    return grade.passed


def _trial_repair_cost(item: TrialInput) -> float:
    if isinstance(item, TrialRecord):
        return float(item.repair_cost_usd)
    return 0.0


def _percentile(values: Sequence[float], percentile: float) -> float:
    if not values:
        return 0.0
    sorted_vals = sorted(values)
    if len(sorted_vals) == 1:
        return float(sorted_vals[0])
    clamped = min(max(percentile, 0.0), 100.0)
    idx = (clamped / 100.0) * (len(sorted_vals) - 1)
    lo = math.floor(idx)
    hi = math.ceil(idx)
    weight = idx - lo
    return float(sorted_vals[lo] * (1.0 - weight) + sorted_vals[hi] * weight)


def compute_repair_metrics(
    trials: Sequence[TrialInput],
    *,
    model_id: str | None = None,
) -> tuple[float, float]:
    """Return ``(pass_at_1_repair, delta_repair)`` across tasks for ``trials``."""
    by_task: dict[str, list[tuple[int, bool, bool]]] = defaultdict(list)
    for item in trials:
        response, grade, _ = _unpack_trial(item)
        if model_id is not None and response.model_id != model_id:
            continue
        by_task[response.task_id].append(
            (response.trial_index, grade.passed, _passed_initial_or_repair(item))
        )

    if not by_task:
        return (0.0, 0.0)

    num_tasks = len(by_task)
    pass_at_1 = (
        sum(
            sum(1.0 for _, init_ok, _ in items if init_ok) / len(items)
            for items in by_task.values()
        )
        / num_tasks
    )
    pass_at_1_repair = (
        sum(
            sum(1.0 for _, _, rep_ok in items if rep_ok) / len(items)
            for items in by_task.values()
        )
        / num_tasks
    )
    return (pass_at_1_repair, pass_at_1_repair - pass_at_1)


def compute_model_metrics(
    trials: Sequence[TrialInput],
    *,
    trials_per_task: int | None = None,
    include_repair: bool | None = None,
) -> dict[str, float]:
    """Compute canonical and extended metrics for a single model or (model, track) slice."""
    if trials_per_task is not None and trials_per_task < 1:
        raise ValueError("trials_per_task must be >= 1")

    effective_repair = (
        any(_has_repair_attempt(item) for item in trials)
        if include_repair is None
        else include_repair
    )

    if not trials:
        empty_metrics: dict[str, float] = {
            "pass_at_1": 0.0,
            "pass_pow_k": 0.0,
            "trials_per_task": float(trials_per_task or 0),
            "mean_score": 0.0,
            "error_rate": 0.0,
            "avg_ttft_ms": 0.0,
            "ttft_p50_ms": 0.0,
            "ttft_p95_ms": 0.0,
            "latency_p50_ms": 0.0,
            "latency_p95_ms": 0.0,
            "avg_tokens_per_sec": 0.0,
            "total_usd_cost": 0.0,
            "cost_per_100_runs_usd": 0.0,
            "total_input_tokens": 0.0,
            "total_billable_output_tokens": 0.0,
            "total_reasoning_tokens": 0.0,
        }
        if effective_repair:
            empty_metrics["pass_at_1_repair"] = 0.0
            empty_metrics["delta_repair"] = 0.0
            empty_metrics["repair_usd_cost"] = 0.0
        return empty_metrics

    unpacked = [_unpack_trial(item) for item in trials]
    by_task: dict[str, list[tuple[ModelResponse, GradeResult, bool]]] = defaultdict(list)
    for item, (response, grade, _) in zip(trials, unpacked, strict=True):
        by_task[response.task_id].append((response, grade, _passed_initial_or_repair(item)))

    for task_items in by_task.values():
        task_items.sort(key=lambda triple: triple[0].trial_index)

    effective_k = (
        trials_per_task
        if trials_per_task is not None
        else max(len(task_items) for task_items in by_task.values())
    )

    num_tasks = len(by_task)
    pass_at_1 = (
        sum(
            sum(1.0 for _, g, _ in task_items if g.passed) / len(task_items)
            for task_items in by_task.values()
        )
        / num_tasks
    )
    pass_at_1_repair = (
        sum(
            sum(1.0 for _, _, rep_ok in task_items if rep_ok) / len(task_items)
            for task_items in by_task.values()
        )
        / num_tasks
    )
    pass_pow_k = (
        sum(
            1.0
            if (
                len(task_items) >= effective_k
                and all(g.passed for _, g, _ in task_items[:effective_k])
            )
            else 0.0
            for task_items in by_task.values()
        )
        / num_tasks
    )

    num_trials = len(unpacked)
    mean_score = sum(g.score for _, g, _ in unpacked) / num_trials
    error_rate = sum(1.0 for r, _, _ in unpacked if r.error is not None) / num_trials

    latencies = [r.total_latency_ms for r, _, _ in unpacked]
    latency_p50_ms = _percentile(latencies, 50.0)
    latency_p95_ms = _percentile(latencies, 95.0)

    ttft_values = [r.ttft_ms for r, _, _ in unpacked if r.ttft_ms is not None]
    avg_ttft_ms = (sum(ttft_values) / len(ttft_values)) if ttft_values else 0.0
    ttft_p50_ms = _percentile(ttft_values, 50.0)
    ttft_p95_ms = _percentile(ttft_values, 95.0)

    tps_values = [r.tokens_per_sec for r, _, _ in unpacked if r.tokens_per_sec is not None]
    avg_tokens_per_sec = (sum(tps_values) / len(tps_values)) if tps_values else 0.0

    repair_usd_cost = sum(_trial_repair_cost(item) for item in trials)
    total_usd_cost = sum(r.estimated_usd_cost for r, _, _ in unpacked) + repair_usd_cost
    cost_per_100_runs_usd = (total_usd_cost / num_trials) * 100.0

    total_input_tokens = float(sum(r.usage.input_tokens for r, _, _ in unpacked))
    total_billable_output_tokens = float(
        sum(r.usage.billable_output_tokens for r, _, _ in unpacked)
    )
    total_reasoning_tokens = float(sum(r.usage.reasoning_tokens for r, _, _ in unpacked))

    metrics: dict[str, float] = {
        "pass_at_1": pass_at_1,
        "pass_pow_k": pass_pow_k,
        "trials_per_task": float(effective_k),
        "mean_score": mean_score,
        "error_rate": error_rate,
        "avg_ttft_ms": avg_ttft_ms,
        "ttft_p50_ms": ttft_p50_ms,
        "ttft_p95_ms": ttft_p95_ms,
        "latency_p50_ms": latency_p50_ms,
        "latency_p95_ms": latency_p95_ms,
        "avg_tokens_per_sec": avg_tokens_per_sec,
        "total_usd_cost": total_usd_cost,
        "cost_per_100_runs_usd": cost_per_100_runs_usd,
        "total_input_tokens": total_input_tokens,
        "total_billable_output_tokens": total_billable_output_tokens,
        "total_reasoning_tokens": total_reasoning_tokens,
    }
    if effective_repair:
        metrics["pass_at_1_repair"] = pass_at_1_repair
        metrics["delta_repair"] = pass_at_1_repair - pass_at_1
        metrics["repair_usd_cost"] = repair_usd_cost
    return metrics


def compute_metrics_by_model(
    trials: Sequence[TrialInput],
    *,
    trials_per_task: int | None = None,
    include_repair: bool | None = None,
) -> dict[str, dict[str, float]]:
    """Compute aggregated metrics keyed by model_id."""
    suite_has_repair = (
        any(_has_repair_attempt(item) for item in trials)
        if include_repair is None
        else include_repair
    )
    grouped: dict[str, list[TrialInput]] = defaultdict(list)
    for item in trials:
        response, _, _ = _unpack_trial(item)
        grouped[response.model_id].append(item)

    return {
        model_id: compute_model_metrics(
            grouped[model_id],
            trials_per_task=trials_per_task,
            include_repair=suite_has_repair,
        )
        for model_id in sorted(grouped)
    }


def compute_metrics_by_track(
    trials: Sequence[TrialInput],
    *,
    trials_per_task: int | None = None,
    include_repair: bool | None = None,
) -> dict[str, dict[TrackType, dict[str, float]]]:
    """Compute aggregated metrics keyed by model_id and track."""
    suite_has_repair = (
        any(_has_repair_attempt(item) for item in trials)
        if include_repair is None
        else include_repair
    )
    grouped: dict[str, dict[TrackType, list[TrialInput]]] = defaultdict(
        lambda: defaultdict(list)
    )
    for item in trials:
        response, _, track = _unpack_trial(item)
        if track is not None:
            grouped[response.model_id][track].append(item)

    result: dict[str, dict[TrackType, dict[str, float]]] = {}
    for model_id in sorted(grouped):
        track_map = grouped[model_id]
        ordered_tracks = [t for t in _TRACK_ORDER if t in track_map]
        for extra_track in sorted(track_map):
            if extra_track not in ordered_tracks:
                ordered_tracks.append(extra_track)
        result[model_id] = {
            track: compute_model_metrics(
                track_map[track],
                trials_per_task=trials_per_task,
                include_repair=suite_has_repair,
            )
            for track in ordered_tracks
        }
    return result


def compute_suite_metrics(
    trials: Sequence[TrialInput],
    *,
    trials_per_task: int | None = None,
    include_repair: bool | None = None,
) -> tuple[dict[str, dict[str, float]], dict[str, dict[TrackType, dict[str, float]]]]:
    """Compute both per-model and per-track metric dictionaries from trial records."""
    suite_has_repair = (
        any(_has_repair_attempt(item) for item in trials)
        if include_repair is None
        else include_repair
    )
    return (
        compute_metrics_by_model(
            trials,
            trials_per_task=trials_per_task,
            include_repair=suite_has_repair,
        ),
        compute_metrics_by_track(
            trials,
            trials_per_task=trials_per_task,
            include_repair=suite_has_repair,
        ),
    )


def _extract_pareto_objectives(metrics: Mapping[str, float]) -> tuple[float, float]:
    accuracy = float(metrics.get("pass_pow_k", metrics.get("pass_at_1", 0.0)))
    if "cost_per_100_runs_usd" in metrics:
        cost = float(metrics["cost_per_100_runs_usd"])
    else:
        cost = float(metrics.get("total_usd_cost", 0.0)) * 100.0
    return (accuracy, cost)


def compute_pareto_frontier(
    metrics_by_model: Mapping[str, Mapping[str, float]],
) -> list[str]:
    """Return non-dominated model IDs (maximizing pass_pow_k, minimizing cost_per_100_runs_usd)."""
    objectives: dict[str, tuple[float, float]] = {
        model_id: _extract_pareto_objectives(metrics)
        for model_id, metrics in metrics_by_model.items()
    }

    frontier: list[str] = []
    eps = 1e-12
    for candidate_id, (cand_acc, cand_cost) in objectives.items():
        dominated = False
        for other_id, (other_acc, other_cost) in objectives.items():
            if other_id == candidate_id:
                continue
            no_worse_acc = other_acc >= cand_acc - eps
            no_worse_cost = other_cost <= cand_cost + eps
            strictly_better = (other_acc > cand_acc + eps) or (other_cost < cand_cost - eps)
            if no_worse_acc and no_worse_cost and strictly_better:
                dominated = True
                break
        if not dominated:
            frontier.append(candidate_id)

    frontier.sort(
        key=lambda m: (-objectives[m][0], objectives[m][1], m),
    )
    return frontier
