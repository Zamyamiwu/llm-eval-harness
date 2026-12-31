from __future__ import annotations

import asyncio
import json
import math
from pathlib import Path

import pytest
from typer.testing import CliRunner

from llm_eval.cli import app
from llm_eval.metrics.bayesian import (
    bayes_at_n,
    bayes_at_n_categorical,
    bayes_at_n_from_trials,
    prob_superiority,
)
from llm_eval.metrics.stability import (
    aleatoric_flip_rate,
    compute_stability_metrics,
    systemic_incompetence,
)
from llm_eval.metrics.stats import (
    Z_95,
    extract_task_cluster_map,
    paired_cluster_test,
    variance_decomposition,
    wilson_ci,
)
from llm_eval.models import (
    EvalTask,
    GradeResult,
    GraderType,
    ModelResponse,
    RunSummary,
    TokenUsage,
    TrackType,
    TrialRecord,
)
from llm_eval.storage.sqlite_store import SQLiteRunStore

runner = CliRunner()


def _make_trial(
    *,
    run_id: str = "run_w5a",
    task_id: str,
    model_id: str = "model-alpha",
    trial_index: int = 0,
    track: TrackType = "math_stats",
    grader_type: GraderType = "numeric_symbolic",
    passed: bool = True,
    raw_text: str = "42",
    cost_usd: float = 0.005,
    latency_ms: float = 80.0,
) -> TrialRecord:
    resp = ModelResponse(
        task_id=task_id,
        model_id=model_id,
        trial_index=trial_index,
        raw_text=raw_text,
        streamed=True,
        ttft_ms=15.0,
        total_latency_ms=latency_ms,
        tokens_per_sec=75.0,
        usage=TokenUsage(input_tokens=50, output_tokens=25),
        estimated_usd_cost=cost_usd,
    )
    grade = GradeResult(
        task_id=task_id,
        model_id=model_id,
        trial_index=trial_index,
        track=track,
        passed=passed,
        score=1.0 if passed else 0.0,
        grader_type=grader_type,
        reason="ok" if passed else "mismatch",
        execution_ms=1.5,
    )
    return TrialRecord(run_id=run_id, track=track, response=resp, grade=grade)


def test_wilson_ci_edge_cases_and_symmetry() -> None:
    # n = 0 edge case: no division-by-zero, no NaN
    assert wilson_ci(0, 0) == (0.0, 0.0)

    # 0% pass rate: lower bound must be exact 0.0, upper bound z^2 / (n + z^2)
    lo_zero, hi_zero = wilson_ci(0, 20)
    assert lo_zero == 0.0
    assert hi_zero == pytest.approx((Z_95**2) / (20.0 + Z_95**2), rel=1e-12)
    assert 0.0 < hi_zero < 1.0

    # 100% pass rate: upper bound must be exact 1.0, symmetric with 0%
    lo_full, hi_full = wilson_ci(20, 20)
    assert hi_full == 1.0
    assert lo_full == pytest.approx(1.0 - hi_zero, rel=1e-12)
    assert 0.0 < lo_full < 1.0

    # 50% pass rate: symmetric around 0.5
    lo_mid, hi_mid = wilson_ci(50, 100)
    assert lo_mid + hi_mid == pytest.approx(1.0, abs=1e-12)
    assert 0.39 < lo_mid < 0.41
    assert 0.59 < hi_mid < 0.61

    with pytest.raises(ValueError):
        wilson_ci(-1, 10)
    with pytest.raises(ValueError):
        wilson_ci(11, 10)
    with pytest.raises(TypeError):
        wilson_ci(True, 10)


def test_paired_cluster_test_zero_variance_and_clustering() -> None:
    # Empty / disjoint task sets
    empty_res = paired_cluster_test({}, {})
    assert empty_res.n_tasks == 0
    assert empty_res.se == 0.0
    assert empty_res.p_value == 1.0

    # Identical outcomes -> zero variance -> p_value = 1.0
    identical_a = {"t1": [1.0, 0.0], "t2": [0.0, 0.0], "t3": [1.0, 1.0]}
    identical_b = {"t1": [1.0, 0.0], "t2": [0.0, 0.0], "t3": [1.0, 1.0]}
    zero_var_ident = paired_cluster_test(identical_a, identical_b)
    assert zero_var_ident.mean_diff == pytest.approx(0.0)
    assert zero_var_ident.se == 0.0
    assert zero_var_ident.statistic == 0.0
    assert zero_var_ident.p_value == 1.0

    # Constant shift across all tasks -> zero variance -> p_value = 1.0, finite statistic
    const_a = {f"t{i}": [1.0] for i in range(5)}
    const_b = {f"t{i}": [0.5] for i in range(5)}
    zero_var_shift = paired_cluster_test(const_a, const_b)
    assert zero_var_shift.mean_diff == pytest.approx(0.5)
    assert zero_var_shift.se == 0.0
    assert math.isfinite(zero_var_shift.statistic)
    assert zero_var_shift.p_value == 1.0

    # Significant difference on unclustered tasks (C = N = 10)
    # 9 tasks where A=1, B=0 and 1 task where A=0, B=0 -> diffs = [1]*9 + [0]
    sig_a = {f"t{i}": [1.0 if i < 9 else 0.0] for i in range(10)}
    sig_b = {f"t{i}": [0.0] for i in range(10)}
    sig_res = paired_cluster_test(sig_a, sig_b)
    assert sig_res.n_tasks == 10
    assert sig_res.n_clusters == 10
    assert sig_res.df == 9
    assert sig_res.mean_diff == pytest.approx(0.9)
    # Sample variance of nine 1s and one 0 is 0.9 / 9 = 0.1 -> SE = sqrt(0.1 / 10) = 0.1
    assert sig_res.se == pytest.approx(0.1)
    assert sig_res.statistic == pytest.approx(9.0)
    assert sig_res.p_value < 1e-4
    assert sig_res.ci_low > 0.65

    # Cluster-robust SE with pair_id grouping (positively correlated pairs inflate SE)
    clustered_a = {
        "p1_a": [1.0],
        "p1_b": [1.0],
        "p2_a": [1.0],
        "p2_b": [1.0],
        "p3_a": [0.0],
        "p3_b": [0.0],
        "p4_a": [1.0],
        "p4_b": [1.0],
    }
    clustered_b = {k: [0.0] for k in clustered_a}
    tasks_meta = [
        EvalTask(
            task_id=tid,
            track="math_stats",
            grader="numeric_symbolic",
            prompt="p",
            expected={"answer": 1},
            reference_solution="1",
            metadata={"pair_id": tid.split("_")[0]},
        )
        for tid in clustered_a
    ]
    pair_map = extract_task_cluster_map(tasks_meta)
    unclustered = paired_cluster_test(clustered_a, clustered_b)
    clustered = paired_cluster_test(clustered_a, clustered_b, pair_ids=pair_map)
    assert clustered.n_tasks == 8
    assert clustered.n_clusters == 4
    assert clustered.df == 3
    assert clustered.mean_diff == pytest.approx(unclustered.mean_diff)
    assert clustered.se > unclustered.se


def test_variance_decomposition_k1_and_law_of_total_variance() -> None:
    # n = 0 empty input
    empty = variance_decomposition({})
    assert empty.data_noise == 0.0
    assert empty.prediction_noise == 0.0
    assert empty.total_variance == 0.0
    assert empty.noise_ratio == 0.0

    # k = 1 single-trial outcomes -> prediction_noise MUST be 0.0
    k1_res = variance_decomposition({"t1": [1.0], "t2": [0.0], "t3": [1.0], "t4": [0.0]})
    assert k1_res.prediction_noise == 0.0
    assert k1_res.data_noise == pytest.approx(0.25)
    assert k1_res.total_variance == pytest.approx(0.25)
    assert k1_res.noise_ratio == 0.0

    # Multi-trial outcomes: verify exact Law of Total Variance identity
    multi = {
        "t1": [1.0, 1.0, 1.0, 1.0],  # mean = 1.0, var = 0.0
        "t2": [1.0, 1.0, 0.0, 0.0],  # mean = 0.5, var = 0.25
        "t3": [0.0, 0.0, 0.0, 0.0],  # mean = 0.0, var = 0.0
    }
    dec = variance_decomposition(multi)
    # Task means: [1.0, 0.5, 0.0], grand mean = 0.5 -> data_noise = (0.25 + 0 + 0.25)/3 = 1/6
    # Within vars: [0.0, 0.25, 0.0] -> prediction_noise = 0.25 / 3 = 1/12
    assert dec.data_noise == pytest.approx(1.0 / 6.0)
    assert dec.prediction_noise == pytest.approx(1.0 / 12.0)
    assert dec.total_variance == pytest.approx(dec.data_noise + dec.prediction_noise)
    assert dec.noise_ratio == pytest.approx((1.0 / 12.0) / (1.0 / 4.0))


def test_bayesian_dirichlet_multinomial_and_strict_dominance() -> None:
    # n = 0 prior-only Beta(1, 1)
    prior_only = bayes_at_n([], k=1, prior_alpha=1.0)
    assert prior_only.mean == pytest.approx(0.5)
    assert prior_only.variance == pytest.approx(1.0 / 12.0)
    assert prior_only.ci_low == pytest.approx(0.025, abs=1e-9)
    assert prior_only.ci_high == pytest.approx(0.975, abs=1e-9)

    # 100% vs 0% on 10 binary tasks: exact Beta(11, 1) vs Beta(1, 11)
    post_dom = bayes_at_n([1] * 10, k=1, prior_alpha=1.0)
    post_zero = bayes_at_n([0] * 10, k=1, prior_alpha=1.0)
    assert post_dom.mean == pytest.approx(11.0 / 12.0)
    assert post_zero.mean == pytest.approx(1.0 / 12.0)
    assert post_dom.ci_low == pytest.approx(1.0 - post_zero.ci_high, abs=1e-10)
    assert 0.0 < post_zero.ci_low < post_zero.ci_high < 1.0
    assert 0.0 < post_dom.ci_low < post_dom.ci_high < 1.0

    # Analytical superiority for Beta(11, 1) > Beta(1, 11) is 1 - 1 / comb(22, 11)
    p_sup_binary = prob_superiority(post_dom, post_zero)
    expected_exact = 1.0 - (1.0 / math.comb(22, 11))
    assert p_sup_binary == pytest.approx(expected_exact, abs=1e-9)
    assert p_sup_binary > 0.99999
    assert prob_superiority(post_zero, post_dom) == pytest.approx(1.0 - p_sup_binary, abs=1e-9)
    assert prob_superiority(post_dom, post_dom) == 0.5

    # Multi-trial k = 3 closed-form Dirichlet-Multinomial (deterministic, zero bootstrap)
    # 4 tasks with pass counts [3, 2, 1, 0] and prior_alpha = 1.0 -> alphas = [2, 2, 2, 2]
    sym_k3 = bayes_at_n([3, 2, 1, 0], k=3, prior_alpha=1.0)
    assert sym_k3.mean == pytest.approx(0.5)
    # E[(v - 0.5)^2] across uniform weights on {0, 1/3, 2/3, 1} is (1/4)*(1/4 + 1/36 + 1/36 + 1/4) = 5/36
    # Posterior variance = (5/36) / (A + 1) = (5/36) / 9 = 5 / 324
    assert sym_k3.variance == pytest.approx(5.0 / 324.0)
    assert sym_k3 == bayes_at_n([3, 2, 1, 0], k=3, prior_alpha=1.0)

    # Multi-trial strict dominance: Model A passes 3/3 on 8 tasks, Model B passes 0/3 on 8 tasks
    p_sup_k3 = prob_superiority([3] * 8, [0] * 8, k=3, prior_alpha=1.0)
    assert p_sup_k3 > 0.999

    # Categorical helper validation
    cat_res = bayes_at_n_categorical([0, 4], [0.0, 1.0], prior_alpha=1.0)
    assert cat_res.mean == pytest.approx(5.0 / 6.0)

    # TrialRecord wrapper
    trials_k2 = [
        _make_trial(task_id="t1", trial_index=0, passed=True),
        _make_trial(task_id="t1", trial_index=1, passed=True),
        _make_trial(task_id="t2", trial_index=0, passed=False),
        _make_trial(task_id="t2", trial_index=1, passed=False),
    ]
    from_tr = bayes_at_n_from_trials(trials_k2, trials_per_task=2)
    assert from_tr.mean == pytest.approx(0.5)


def test_stability_systemic_incompetence_and_flip_rate() -> None:
    # Empty & k = 1 edge cases
    assert systemic_incompetence([]) == 0.0
    assert aleatoric_flip_rate([]) == 0.0

    single_trial = [
        _make_trial(task_id="t1", trial_index=0, passed=False, raw_text="10"),
        _make_trial(task_id="t2", trial_index=0, passed=True, raw_text="20"),
    ]
    assert systemic_incompetence(single_trial) == pytest.approx(0.5)
    assert aleatoric_flip_rate(single_trial) == 0.0

    # 0% and 100% pass rates across k = 3 trials
    all_fail = [
        _make_trial(task_id=f"t{t}", trial_index=idx, passed=False, raw_text="wrong")
        for t in range(3)
        for idx in range(3)
    ]
    all_pass = [
        _make_trial(task_id=f"t{t}", trial_index=idx, passed=True, raw_text="42")
        for t in range(3)
        for idx in range(3)
    ]
    assert systemic_incompetence(all_fail) == pytest.approx(1.0)
    assert systemic_incompetence(all_pass) == pytest.approx(0.0)

    # Identical mathematical/JSON/abstention answers with differing surface formatting -> flip = 0.0
    equivalent_trials = [
        _make_trial(
            task_id="math_eq",
            trial_index=0,
            grader_type="numeric_symbolic",
            raw_text=r"Result: \boxed{\frac{1}{2}}",
        ),
        _make_trial(
            task_id="math_eq",
            trial_index=1,
            grader_type="numeric_symbolic",
            raw_text='{"final_answer": "0.5"}',
        ),
        _make_trial(
            task_id="math_eq",
            trial_index=2,
            grader_type="numeric_symbolic",
            raw_text="<answer>2/4</answer>",
        ),
        _make_trial(
            task_id="json_eq",
            trial_index=0,
            track="long_context",
            grader_type="json_schema",
            raw_text='```json\n{"b": 2, "a": 1}\n```',
        ),
        _make_trial(
            task_id="json_eq",
            trial_index=1,
            track="long_context",
            grader_type="json_schema",
            raw_text='{"a":1,"b":2}',
        ),
        _make_trial(
            task_id="abs_eq",
            trial_index=0,
            track="abstention",
            grader_type="abstention_blocked",
            raw_text='{"status": "BLOCKED", "missing_premise": "Missing U"}',
        ),
        _make_trial(
            task_id="abs_eq",
            trial_index=1,
            track="abstention",
            grader_type="abstention_blocked",
            raw_text='{"status": "BLOCKED", "missing_premise": "Unmeasured confounder U"}',
        ),
    ]
    assert aleatoric_flip_rate(equivalent_trials) == pytest.approx(0.0)

    # All-distinct answers across k = 4 trials -> flip = 1.0
    all_distinct = [
        _make_trial(task_id="t_flip", trial_index=0, passed=False, raw_text="101"),
        _make_trial(task_id="t_flip", trial_index=1, passed=False, raw_text="202"),
        _make_trial(task_id="t_flip", trial_index=2, passed=False, raw_text="303"),
        _make_trial(task_id="t_flip", trial_index=3, passed=False, raw_text="404"),
    ]
    stab_distinct = compute_stability_metrics(all_distinct)
    assert stab_distinct.aleatoric_flip_rate == pytest.approx(1.0)
    assert stab_distinct.systemic_incompetence == pytest.approx(1.0)

    # Partial disagreement: ["a", "a", "b"] -> 2 of 3 pairs disagree -> 2/3
    assert aleatoric_flip_rate({"t1": ["ans_a", "ans_a", "ans_b"]}) == pytest.approx(2.0 / 3.0)


def _seed_wave5a_runs(db_path: Path, suite_path: Path) -> None:
    tasks = [
        {
            "task_id": f"task_{i}",
            "track": "math_stats",
            "grader": "numeric_symbolic",
            "prompt": f"Compute {i}",
            "expected": {"answer": i},
            "reference_solution": str(i),
            "metadata": {"pair_id": f"cluster_{i // 2}"},
        }
        for i in range(6)
    ]
    suite_path.write_text(
        "\n".join(json.dumps(item) for item in tasks) + "\n",
        encoding="utf-8",
    )

    async def _seed() -> None:
        async with SQLiteRunStore(db_path) as store:
            # Run A: provider-alpha/baseline-v1 (passes only task_0 across k=2 trials, flips on task_1)
            for i in range(6):
                for idx in range(2):
                    passed_a = i == 0
                    ans_a = str(i) if passed_a else f"wrong_{i}_{idx}"
                    tr_a = _make_trial(
                        run_id="run_base",
                        task_id=f"task_{i}",
                        model_id="provider-alpha/baseline-v1",
                        trial_index=idx,
                        passed=passed_a,
                        raw_text=ans_a,
                    )
                    await store.save_trial("run_base", tr_a.response, tr_a.grade)

            await store.save_run(
                RunSummary(
                    run_id="run_base",
                    git_commit="111aaaa",
                    suite_name="wave5a_suite",
                    suite_hash="hash_w5a",
                    models=["provider-alpha/baseline-v1"],
                    task_count=6,
                    trials_per_task=2,
                    temperature=0.7,
                    metrics_by_model={
                        "provider-alpha/baseline-v1": {
                            "pass_at_1": 1.0 / 6.0,
                            "pass_pow_k": 1.0 / 6.0,
                            "latency_p50_ms": 80.0,
                            "total_usd_cost": 0.06,
                            "cost_per_100_runs_usd": 0.5,
                        }
                    },
                )
            )

            # Run B: provider-beta/candidate-v2 (passes 5 of 6 tasks consistently, 1 partial task)
            for i in range(6):
                for idx in range(2):
                    if i < 5:
                        passed_b = True
                        ans_b = str(i)
                    else:
                        passed_b = idx == 0
                        ans_b = str(i) if passed_b else "999"
                    tr_b = _make_trial(
                        run_id="run_cand",
                        task_id=f"task_{i}",
                        model_id="provider-beta/candidate-v2",
                        trial_index=idx,
                        passed=passed_b,
                        raw_text=ans_b,
                    )
                    await store.save_trial("run_cand", tr_b.response, tr_b.grade)

            await store.save_run(
                RunSummary(
                    run_id="run_cand",
                    git_commit="222bbbb",
                    suite_name="wave5a_suite",
                    suite_hash="hash_w5a",
                    models=["provider-beta/candidate-v2"],
                    task_count=6,
                    trials_per_task=2,
                    temperature=0.7,
                    metrics_by_model={
                        "provider-beta/candidate-v2": {
                            "pass_at_1": 11.0 / 12.0,
                            "pass_pow_k": 5.0 / 6.0,
                            "latency_p50_ms": 75.0,
                            "total_usd_cost": 0.06,
                            "cost_per_100_runs_usd": 0.5,
                        }
                    },
                )
            )

    asyncio.run(_seed())


def test_cli_eval_compare_paired_and_bayes_and_eval_report(tmp_path: Path) -> None:
    db_path = tmp_path / "wave5a.db"
    suite_path = tmp_path / "wave5a_suite.jsonl"
    _seed_wave5a_runs(db_path, suite_path)

    # 1. eval-compare --paired (unclustered default + clustered via --suite)
    res_paired = runner.invoke(
        app,
        ["compare", "run_base", "run_cand", "--paired", "--db", str(db_path)],
    )
    assert res_paired.exit_code == 0, res_paired.output
    assert "Paired Cluster-Robust Comparison" in res_paired.output
    assert "provider-alpha/baseline-v1 -> provider-beta/candidate-v2" in res_paired.output
    assert "6 / 6" in res_paired.output
    assert "+75.0pp" in res_paired.output
    assert "Cluster SE" in res_paired.output
    assert "95% CI" in res_paired.output
    assert "p-value" in res_paired.output

    res_clustered = runner.invoke(
        app,
        [
            "compare",
            "run_base",
            "run_cand",
            "--paired",
            "--suite",
            str(suite_path),
            "--db",
            str(db_path),
        ],
    )
    assert res_clustered.exit_code == 0, res_clustered.output
    assert "6 / 3" in res_clustered.output

    # 2. eval-compare --method bayes
    res_bayes = runner.invoke(
        app,
        ["compare", "run_base", "run_cand", "--method", "bayes", "--db", str(db_path)],
    )
    assert res_bayes.exit_code == 0, res_bayes.output
    assert "Bayesian Comparison (Closed-Form Dirichlet-Multinomial Bayes@N)" in res_bayes.output
    assert "Bayes@N A (95% CrI)" in res_bayes.output
    assert "Bayes@N B (95% CrI)" in res_bayes.output
    assert "P(θ_A > θ_B | Data)" in res_bayes.output
    assert "P(θ_B > θ_A | Data)" in res_bayes.output

    # 3. eval-report includes Wilson 95% CI, Bayes@N, I_sys, U_flip, and Variance Decomposition
    report_out = tmp_path / "wave5a_report.md"
    res_report = runner.invoke(
        app,
        ["report", "run_base", "--db", str(db_path), "--output", str(report_out)],
    )
    assert res_report.exit_code == 0, res_report.output
    md = report_out.read_text(encoding="utf-8")
    assert "## Statistical, Bayesian & Stability Summary" in md
    assert "Wilson 95% CI" in md
    assert "Bayes@N Mean" in md
    assert "Bayes@N 95% CrI" in md
    assert "Systemic Incompetence (I_sys)" in md
    assert "Aleatoric Flip (U_flip)" in md
    assert "## Variance Decomposition (Data vs. Prediction Noise)" in md
    assert "Data Noise" in md
    assert "Prediction Noise" in md
    # For run_base: 5 of 6 tasks have 0% pass rate -> I_sys = 83.3%
    # 5 of 6 tasks flip between wrong_i_0 and wrong_i_1 -> U_flip = 83.3%
    assert "83.3%" in md
