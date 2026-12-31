from __future__ import annotations

import pytest

from llm_eval.metrics.engine import (
    compute_metrics_by_model,
    compute_metrics_by_track,
    compute_model_metrics,
    compute_pareto_frontier,
    compute_suite_metrics,
)
from llm_eval.models import (
    CANONICAL_METRIC_KEYS,
    GradeResult,
    ModelResponse,
    TokenUsage,
    TrackType,
    TrialRecord,
)


def _trial(
    *,
    run_id: str = "run_1",
    task_id: str,
    model_id: str = "model_a",
    trial_index: int = 0,
    track: TrackType = "math_stats",
    passed: bool,
    score: float | None = None,
    latency_ms: float = 100.0,
    ttft_ms: float | None = 20.0,
    cost_usd: float = 0.01,
    error: str | None = None,
) -> TrialRecord:
    actual_score = score if score is not None else (1.0 if passed else 0.0)
    resp = ModelResponse(
        task_id=task_id,
        model_id=model_id,
        trial_index=trial_index,
        raw_text="answer",
        streamed=ttft_ms is not None,
        ttft_ms=ttft_ms,
        total_latency_ms=latency_ms,
        tokens_per_sec=50.0,
        usage=TokenUsage(
            input_tokens=100,
            output_tokens=40,
            reasoning_tokens=10,
            reasoning_included_in_output=False,
        ),
        estimated_usd_cost=cost_usd,
        error=error,
    )
    grade = GradeResult(
        task_id=task_id,
        model_id=model_id,
        trial_index=trial_index,
        track=track,
        passed=passed,
        score=actual_score,
        grader_type="numeric_symbolic",
        reason="graded",
        execution_ms=1.0,
    )
    return TrialRecord(run_id=run_id, track=track, response=resp, grade=grade)


def test_pass_at_1_vs_pass_pow_3_math_accuracy() -> None:
    # 4 tasks, k=3 trials each:
    # t1: [T, T, T] -> single-trial rate = 3/3 = 1.0, all 3 pass = 1
    # t2: [T, T, F] -> single-trial rate = 2/3,       all 3 pass = 0
    # t3: [T, F, F] -> single-trial rate = 1/3,       all 3 pass = 0
    # t4: [F, F, F] -> single-trial rate = 0/3 = 0.0, all 3 pass = 0
    outcomes_by_task = {
        "t1": [True, True, True],
        "t2": [True, True, False],
        "t3": [True, False, False],
        "t4": [False, False, False],
    }
    records = [
        _trial(task_id=tid, trial_index=idx, passed=ok)
        for tid, outcomes in outcomes_by_task.items()
        for idx, ok in enumerate(outcomes)
    ]

    metrics = compute_model_metrics(records, trials_per_task=3)

    for key in CANONICAL_METRIC_KEYS:
        assert key in metrics

    # Mean single-trial pass rate = (1.0 + 2/3 + 1/3 + 0.0) / 4 = 0.5
    assert metrics["pass_at_1"] == pytest.approx(0.5)
    # Fraction of tasks where ALL 3 trials passed = 1 / 4 = 0.25
    assert metrics["pass_pow_k"] == pytest.approx(0.25)
    assert metrics["trials_per_task"] == pytest.approx(3.0)


def test_latency_percentiles_ttft_and_cost_calculations() -> None:
    records = [
        _trial(
            task_id="t1",
            trial_index=0,
            passed=True,
            latency_ms=100.0,
            ttft_ms=10.0,
            cost_usd=0.01,
        ),
        _trial(
            task_id="t2",
            trial_index=0,
            passed=True,
            latency_ms=200.0,
            ttft_ms=None,  # non-streaming response should be ignored in TTFT average
            cost_usd=0.02,
        ),
        _trial(
            task_id="t3",
            trial_index=0,
            passed=False,
            latency_ms=300.0,
            ttft_ms=50.0,
            cost_usd=0.03,
            error="timeout",
        ),
    ]

    metrics = compute_model_metrics(records)
    assert metrics["latency_p50_ms"] == pytest.approx(200.0)
    assert metrics["latency_p95_ms"] == pytest.approx(290.0)
    assert metrics["avg_ttft_ms"] == pytest.approx(30.0)
    assert metrics["total_usd_cost"] == pytest.approx(0.06)
    # Mean trial cost = $0.02 -> 100 runs = $2.00
    assert metrics["cost_per_100_runs_usd"] == pytest.approx(2.0)
    assert metrics["error_rate"] == pytest.approx(1.0 / 3.0)
    # billable_output_tokens = 40 + 10 = 50 per trial * 3 = 150
    assert metrics["total_billable_output_tokens"] == pytest.approx(150.0)


def test_per_model_and_per_track_metrics_from_tuples_and_records() -> None:
    records = [
        _trial(task_id="m1", model_id="alpha", track="math_stats", passed=True, cost_usd=0.01),
        _trial(
            task_id="s1",
            model_id="alpha",
            track="systems_code",
            passed=False,
            cost_usd=0.03,
        ),
        _trial(task_id="m1", model_id="beta", track="math_stats", passed=True, cost_usd=0.005),
        _trial(
            task_id="s1",
            model_id="beta",
            track="systems_code",
            passed=True,
            cost_usd=0.005,
        ),
    ]
    tuple_pairs = [(r.response, r.grade) for r in records]

    by_model_rec, by_track_rec = compute_suite_metrics(records, trials_per_task=1)
    by_model_tup = compute_metrics_by_model(tuple_pairs, trials_per_task=1)
    by_track_tup = compute_metrics_by_track(tuple_pairs, trials_per_task=1)

    assert by_model_rec == by_model_tup
    assert by_track_rec == by_track_tup

    assert by_model_rec["alpha"]["pass_at_1"] == pytest.approx(0.5)
    assert by_model_rec["beta"]["pass_at_1"] == pytest.approx(1.0)
    assert by_track_rec["alpha"]["math_stats"]["pass_pow_k"] == pytest.approx(1.0)
    assert by_track_rec["alpha"]["systems_code"]["pass_pow_k"] == pytest.approx(0.0)


def test_compute_pareto_frontier() -> None:
    metrics_by_model = {
        "cheap_fast": {"pass_pow_k": 0.70, "cost_per_100_runs_usd": 0.25},
        "mid_dominated": {"pass_pow_k": 0.68, "cost_per_100_runs_usd": 0.80},
        "balanced_frontier": {"pass_pow_k": 0.88, "cost_per_100_runs_usd": 1.20},
        "same_acc_pricier": {"pass_pow_k": 0.88, "cost_per_100_runs_usd": 2.50},
        "flagship_frontier": {"pass_pow_k": 0.96, "cost_per_100_runs_usd": 4.00},
    }

    frontier = compute_pareto_frontier(metrics_by_model)
    assert frontier == ["flagship_frontier", "balanced_frontier", "cheap_fast"]
    assert compute_pareto_frontier({}) == []
