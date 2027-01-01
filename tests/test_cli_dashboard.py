from __future__ import annotations

import asyncio
import json
import re
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from types import ModuleType

import pytest
from typer.testing import CliRunner

from llm_eval.cli import app, main
from llm_eval.dashboard.html_ui import generate_html_dashboard
from llm_eval.dashboard.report import generate_markdown_report
from llm_eval.interfaces import BaseGrader, BaseProvider, RunStoreProtocol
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

XSS_PAYLOAD = "</script><img src=x onerror=alert(1)>"
runner = CliRunner()


def _make_trial(
    *,
    run_id: str,
    task_id: str,
    model_id: str,
    trial_index: int = 0,
    track: TrackType = "math_stats",
    passed: bool = True,
    latency_ms: float = 100.0,
    cost_usd: float = 0.01,
    raw_text: str = "ok",
    reason: str = "matched",
    error: str | None = None,
    repair_attempted: bool = False,
    repair_passed: bool | None = None,
    repair_latency_ms: float | None = None,
    repair_cost_usd: float = 0.0,
    repair_failure_reason: str | None = None,
) -> TrialRecord:
    resp = ModelResponse(
        task_id=task_id,
        model_id=model_id,
        trial_index=trial_index,
        raw_text=raw_text,
        streamed=True,
        ttft_ms=25.0,
        total_latency_ms=latency_ms,
        tokens_per_sec=60.0,
        usage=TokenUsage(input_tokens=40, output_tokens=20),
        estimated_usd_cost=cost_usd,
        error=error,
    )
    grade = GradeResult(
        task_id=task_id,
        model_id=model_id,
        trial_index=trial_index,
        track=track,
        passed=passed,
        score=1.0 if passed else 0.0,
        grader_type="numeric_symbolic",
        reason=reason,
        execution_ms=2.0,
    )
    return TrialRecord(
        run_id=run_id,
        track=track,
        response=resp,
        grade=grade,
        repair_attempted=repair_attempted,
        repair_passed=repair_passed,
        repair_latency_ms=repair_latency_ms,
        repair_cost_usd=repair_cost_usd,
        repair_failure_reason=repair_failure_reason,
    )


def test_html_dashboard_escapes_xss_payload() -> None:
    malicious_model = f"evil-model-{XSS_PAYLOAD}"
    clean_model = "safe-frontier-model"
    trials = [
        _make_trial(
            run_id=f"run-{XSS_PAYLOAD}",
            task_id=f"task-{XSS_PAYLOAD}",
            model_id=malicious_model,
            track="abstention",
            passed=False,
            cost_usd=0.05,
            raw_text=XSS_PAYLOAD,
            reason=f"Failed: {XSS_PAYLOAD}",
            error=f"Err: {XSS_PAYLOAD}",
        ),
        _make_trial(
            run_id=f"run-{XSS_PAYLOAD}",
            task_id="task-clean",
            model_id=clean_model,
            track="math_stats",
            passed=True,
            cost_usd=0.005,
        ),
    ]
    summary = RunSummary(
        run_id=f"run-{XSS_PAYLOAD}",
        git_commit="deadbeef",
        suite_name=f"suite-{XSS_PAYLOAD}",
        suite_hash="hash_xss",
        models=[malicious_model, clean_model],
        task_count=2,
        trials_per_task=1,
        temperature=0.0,
        metrics_by_model={
            malicious_model: {
                "pass_at_1": 0.0,
                "pass_pow_k": 0.0,
                "latency_p50_ms": 100.0,
                "latency_p95_ms": 100.0,
                "avg_ttft_ms": 25.0,
                "total_usd_cost": 0.05,
                "cost_per_100_runs_usd": 5.0,
            },
            clean_model: {
                "pass_at_1": 1.0,
                "pass_pow_k": 1.0,
                "latency_p50_ms": 80.0,
                "latency_p95_ms": 80.0,
                "avg_ttft_ms": 20.0,
                "total_usd_cost": 0.005,
                "cost_per_100_runs_usd": 0.5,
            },
        },
    )

    html_doc = generate_html_dashboard(summary, trials)

    # Raw XSS payload must NEVER appear unescaped anywhere in HTML or <script> blocks
    assert XSS_PAYLOAD not in html_doc
    assert "</script><img" not in html_doc
    assert "<img src=x" not in html_doc
    assert "&lt;/script&gt;&lt;img src=x onerror=alert(1)&gt;" in html_doc

    # Charts and CSP must be present
    assert 'id="pareto-svg"' in html_doc
    assert 'id="track-svg"' in html_doc
    assert "Content-Security-Policy" in html_doc

    # Embedded JSON script block must decode back losslessly via JSON.parse / json.loads
    match = re.search(
        r'<script id="eval-payload" type="application/json">(.*?)</script>',
        html_doc,
        flags=re.DOTALL,
    )
    assert match is not None
    raw_script_json = match.group(1)
    assert "</" not in raw_script_json
    decoded = json.loads(raw_script_json)
    assert decoded["run_id"] == f"run-{XSS_PAYLOAD}"
    assert decoded["pareto_frontier"] == [clean_model]


def test_markdown_report_sanitizes_cells_and_marks_pareto() -> None:
    tricky_model = "model|pipe\nbreak"
    best_model = "frontier-pro"
    trials = [
        _make_trial(
            run_id="run_md",
            task_id="task|1\nrow",
            model_id=tricky_model,
            track="systems_code",
            passed=False,
            cost_usd=0.04,
            reason="bad | pipe\r\nand newline",
        ),
        _make_trial(
            run_id="run_md",
            task_id="task_2",
            model_id=best_model,
            track="math_stats",
            passed=True,
            cost_usd=0.01,
            reason="clean pass",
        ),
    ]
    summary = RunSummary(
        run_id="run_md",
        git_commit="1234567",
        suite_name="core|suite\nv1",
        suite_hash="h_md",
        models=[best_model, tricky_model],
        task_count=2,
        trials_per_task=1,
        metrics_by_model={},
    )

    md = generate_markdown_report(summary, trials)
    assert "★ Pareto Optimal" in md
    assert "model\\|pipe break" in md
    assert "bad \\| pipe and newline" in md
    assert "## Per-Track Breakdown" in md


def _seed_two_runs(db_path: Path) -> None:
    async def _seed() -> None:
        async with SQLiteRunStore(db_path) as store:
            t_a1 = _make_trial(
                run_id="run_a",
                task_id="t1",
                model_id="gemini-flash",
                track="math_stats",
                passed=True,
                latency_ms=150.0,
                cost_usd=0.01,
            )
            t_a2 = _make_trial(
                run_id="run_a",
                task_id="t2",
                model_id="gemini-flash",
                track="systems_code",
                passed=False,
                latency_ms=170.0,
                cost_usd=0.01,
            )
            await store.save_trial("run_a", t_a1.response, t_a1.grade)
            await store.save_trial("run_a", t_a2.response, t_a2.grade)
            await store.save_run(
                RunSummary(
                    run_id="run_a",
                    git_commit="aaa111",
                    suite_name="core",
                    suite_hash="same_hash",
                    models=["gemini-flash"],
                    task_count=2,
                    trials_per_task=1,
                    temperature=0.0,
                    metrics_by_model={
                        "gemini-flash": {
                            "pass_at_1": 0.5,
                            "pass_pow_k": 0.5,
                            "latency_p50_ms": 160.0,
                            "total_usd_cost": 0.02,
                            "cost_per_100_runs_usd": 1.0,
                        }
                    },
                )
            )

            t_b1 = _make_trial(
                run_id="run_b",
                task_id="t1",
                model_id="gemini-flash",
                track="math_stats",
                passed=True,
                latency_ms=110.0,
                cost_usd=0.008,
            )
            t_b2 = _make_trial(
                run_id="run_b",
                task_id="t2",
                model_id="gemini-flash",
                track="systems_code",
                passed=True,
                latency_ms=130.0,
                cost_usd=0.008,
                reason=XSS_PAYLOAD,
            )
            await store.save_trial("run_b", t_b1.response, t_b1.grade)
            await store.save_trial("run_b", t_b2.response, t_b2.grade)
            await store.save_run(
                RunSummary(
                    run_id="run_b",
                    git_commit="bbb222",
                    suite_name="core",
                    suite_hash="same_hash",
                    models=["gemini-flash"],
                    task_count=2,
                    trials_per_task=1,
                    temperature=0.0,
                    metrics_by_model={
                        "gemini-flash": {
                            "pass_at_1": 1.0,
                            "pass_pow_k": 1.0,
                            "latency_p50_ms": 120.0,
                            "total_usd_cost": 0.016,
                            "cost_per_100_runs_usd": 0.8,
                        }
                    },
                )
            )

    asyncio.run(_seed())


def test_cli_runner_compare_report_and_dashboard(tmp_path: Path) -> None:
    db_path = tmp_path / "cli.db"
    _seed_two_runs(db_path)

    # 1. eval-compare via CliRunner
    cmp_res = runner.invoke(app, ["compare", "run_a", "run_b", "--db", str(db_path)])
    assert cmp_res.exit_code == 0, cmp_res.output
    assert "gemini-flash" in cmp_res.output
    assert "+50.0pp" in cmp_res.output
    assert "-40.0ms" in cmp_res.output
    assert "+1 improved" in cmp_res.output

    # Missing run exits non-zero
    missing_res = runner.invoke(app, ["compare", "run_a", "nope", "--db", str(db_path)])
    assert missing_res.exit_code == 1

    # 2. eval-report via CliRunner (both stdout and file output)
    rep_stdout = runner.invoke(app, ["report", "run_b", "--db", str(db_path)])
    assert rep_stdout.exit_code == 0, rep_stdout.output
    assert "# LLM Evaluation Report" in rep_stdout.output
    assert "★ Pareto Optimal" in rep_stdout.output

    md_file = tmp_path / "out" / "report.md"
    rep_file = runner.invoke(
        app,
        ["report", "run_b", "--db", str(db_path), "--output", str(md_file)],
    )
    assert rep_file.exit_code == 0, rep_file.output
    assert md_file.exists()
    assert "gemini-flash" in md_file.read_text(encoding="utf-8")

    # 3. eval-dashboard via CliRunner (with XSS payload stored in run_b)
    html_file = tmp_path / "out" / "dashboard.html"
    dash_res = runner.invoke(
        app,
        ["dashboard", "run_b", "--db", str(db_path), "--output", str(html_file)],
    )
    assert dash_res.exit_code == 0, dash_res.output
    assert html_file.exists()
    rendered_html = html_file.read_text(encoding="utf-8")
    assert XSS_PAYLOAD not in rendered_html
    assert "&lt;/script&gt;&lt;img src=x onerror=alert(1)&gt;" in rendered_html

    # 4. Binary-name dispatch via main()
    orig_argv0 = sys.argv[0]
    try:
        sys.argv[0] = "/usr/local/bin/eval-report"
        with pytest.raises(SystemExit) as exc_info:
            main(["run_a", "--db", str(db_path), "--output", str(tmp_path / "via_main.md")])
        assert exc_info.value.code == 0
        assert (tmp_path / "via_main.md").exists()
    finally:
        sys.argv[0] = orig_argv0


def test_cli_runner_eval_run_with_lazy_injected_mocks(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    suite_file = tmp_path / "mini_suite.jsonl"
    task_data = {
        "task_id": "t_lazy_1",
        "track": "math_stats",
        "grader": "numeric_symbolic",
        "prompt": "What is 2+2?",
        "expected": {"answer": 4},
        "reference_solution": "4",
    }
    suite_file.write_text(json.dumps(task_data) + "\n", encoding="utf-8")

    class _FakeProvider(BaseProvider):
        def __init__(self, mid: str = "mock-lazy") -> None:
            self._mid = mid

        @property
        def model_id(self) -> str:
            return self._mid

        async def generate(
            self,
            prompt: str,
            *,
            task_id: str,
            trial_index: int = 0,
            temperature: float = 0.0,
            timeout_sec: float = 60.0,
            stream: bool = True,
            max_tokens: int | None = None,
        ) -> ModelResponse:
            return ModelResponse(
                task_id=task_id,
                model_id=self._mid,
                trial_index=trial_index,
                raw_text="4",
                streamed=stream,
                ttft_ms=10.0,
                total_latency_ms=25.0,
                usage=TokenUsage(input_tokens=10, output_tokens=5),
                estimated_usd_cost=0.001,
            )

    class _FakeGrader(BaseGrader):
        @property
        def grader_type(self) -> GraderType:
            return "numeric_symbolic"

        async def grade(self, task: EvalTask, response: ModelResponse) -> GradeResult:
            return GradeResult(
                task_id=task.task_id,
                model_id=response.model_id,
                trial_index=response.trial_index,
                track=task.track,
                passed=True,
                score=1.0,
                grader_type="numeric_symbolic",
                reason="ok",
                execution_ms=0.5,
            )

    class _FakeRunner:
        async def run_suite(
            self,
            *,
            tasks: Sequence[EvalTask],
            providers: Sequence[BaseProvider],
            graders: Mapping[GraderType, BaseGrader],
            store: RunStoreProtocol,
            trials_per_task: int = 1,
            temperature: float = 0.0,
            suite_name: str = "",
            max_concurrency: int = 8,
        ) -> RunSummary:
            for t in tasks:
                for p in providers:
                    for idx in range(trials_per_task):
                        resp = await p.generate(t.prompt, task_id=t.task_id, trial_index=idx)
                        grade = await graders[t.grader].grade(t, resp)
                        await store.save_trial("run_mock_1", resp, grade)
            summary = RunSummary(
                run_id="run_mock_1",
                git_commit="mocksha",
                suite_name=suite_name,
                suite_hash="mockhash",
                models=[p.model_id for p in providers],
                task_count=len(tasks),
                trials_per_task=trials_per_task,
                temperature=temperature,
                metrics_by_model={p.model_id: {"pass_at_1": 1.0} for p in providers},
            )
            await store.save_run(summary)
            return summary

    prov_mod = ModuleType("llm_eval.providers")
    prov_mod.create_provider = lambda mid: _FakeProvider(mid)  # type: ignore[attr-defined]
    grad_mod = ModuleType("llm_eval.graders")
    grad_mod.build_default_graders = (  # type: ignore[attr-defined]
        lambda judge_provider=None: {"numeric_symbolic": _FakeGrader()}
    )
    run_mod = ModuleType("llm_eval.runner")
    run_mod.AsyncEvalRunner = _FakeRunner  # type: ignore[attr-defined]
    run_mod.EvalRunner = _FakeRunner  # type: ignore[attr-defined]

    db_path = tmp_path / "lazy_run.db"
    jsonl_out = tmp_path / "lazy.jsonl"
    monkeypatch.setitem(sys.modules, "llm_eval.providers", prov_mod)
    monkeypatch.setitem(sys.modules, "llm_eval.graders", grad_mod)
    monkeypatch.setitem(sys.modules, "llm_eval.runner", run_mod)

    res = runner.invoke(
        app,
        [
            "run",
            "--suite",
            str(suite_file),
            "--model",
            "mock-lazy",
            "--trials",
            "2",
            "--db",
            str(db_path),
            "--output-jsonl",
            str(jsonl_out),
        ],
    )
    assert res.exit_code == 0, res.output
    assert "run_mock_1" in res.output
    assert jsonl_out.exists()
    assert len(jsonl_out.read_text(encoding="utf-8").strip().splitlines()) == 2


def test_html_dashboard_renders_wave5a_metrics_and_escapes_repair_xss() -> None:
    local_model = "ollama/qwen2.5-coder:7b"
    api_model = f"custom-api/model-{XSS_PAYLOAD}"
    trials = [
        # local_model: task_1 passes 2/2, task_2 fails trial 0 (repaired!) & fails trial 1 (repair fails)
        _make_trial(
            run_id="run_w5a_dash",
            task_id="task_1",
            model_id=local_model,
            trial_index=0,
            passed=True,
            raw_text="10",
        ),
        _make_trial(
            run_id="run_w5a_dash",
            task_id="task_1",
            model_id=local_model,
            trial_index=1,
            passed=True,
            raw_text="10",
        ),
        _make_trial(
            run_id="run_w5a_dash",
            task_id="task_2",
            model_id=local_model,
            trial_index=0,
            passed=False,
            raw_text="11",
            repair_attempted=True,
            repair_passed=True,
            repair_latency_ms=42.0,
            repair_cost_usd=0.002,
        ),
        _make_trial(
            run_id="run_w5a_dash",
            task_id="task_2",
            model_id=local_model,
            trial_index=1,
            passed=False,
            raw_text="12",
            repair_attempted=True,
            repair_passed=False,
            repair_latency_ms=48.0,
            repair_cost_usd=0.002,
            repair_failure_reason=f"Repair fail: {XSS_PAYLOAD}",
        ),
        # api_model: fails both tasks across k=2
        _make_trial(
            run_id="run_w5a_dash",
            task_id="task_1",
            model_id=api_model,
            trial_index=0,
            passed=False,
            raw_text="bad_a",
            repair_attempted=True,
            repair_passed=False,
            repair_latency_ms=55.0,
            repair_cost_usd=0.005,
            repair_failure_reason=f"Unsafe tag {XSS_PAYLOAD}",
        ),
        _make_trial(
            run_id="run_w5a_dash",
            task_id="task_1",
            model_id=api_model,
            trial_index=1,
            passed=False,
            raw_text="bad_b",
            repair_attempted=True,
            repair_passed=False,
            repair_latency_ms=55.0,
            repair_cost_usd=0.005,
            repair_failure_reason="Still wrong",
        ),
    ]
    summary = RunSummary(
        run_id="run_w5a_dash",
        git_commit="c0ffee1",
        suite_name="wave5a-agnostic",
        suite_hash="hash_w5a_dash",
        models=[local_model, api_model],
        task_count=2,
        trials_per_task=2,
        temperature=0.7,
        metrics_by_model={},
    )

    html_doc = generate_html_dashboard(summary, trials)

    # Wave 5A section and metrics must render cleanly for arbitrary provider/model IDs
    assert 'id="wave5a-section"' in html_doc
    assert "Statistical, Bayesian, Stability &amp; Noise Analysis" in html_doc
    assert "Wilson 95% CI" in html_doc
    assert "Bayes@N (95% CrI)" in html_doc
    assert "Systemic Incompetence (I_sys)" in html_doc
    assert "Aleatoric Flip (U_flip)" in html_doc
    assert "Data vs. Prediction Noise" in html_doc
    assert "pass@1_repair (&Delta;_repair)" in html_doc
    assert 'id="btn-metric-repair"' in html_doc
    assert "ollama/qwen2.5-coder:7b" in html_doc
    # local_model: initial pass@1 = 0.5, pass@1_repair = (1.0 + 0.5)/2 = 0.75 -> +25.0pp
    assert "75.0%" in html_doc
    assert "+25.0pp" in html_doc

    # Strict XSS defense across HTML body and embedded JSON script
    assert XSS_PAYLOAD not in html_doc
    assert "</script><img" not in html_doc
    assert "<img src=x" not in html_doc
    assert "&lt;/script&gt;&lt;img src=x onerror=alert(1)&gt;" in html_doc

    match = re.search(
        r'<script id="eval-payload" type="application/json">(.*?)</script>',
        html_doc,
        flags=re.DOTALL,
    )
    assert match is not None
    raw_json = match.group(1)
    assert "</" not in raw_json
    decoded = json.loads(raw_json)
    assert decoded["wave5a_by_model"][local_model]["delta_repair"] == pytest.approx(0.25)
    assert decoded["wave5a_by_model"][api_model]["systemic_incompetence"] == pytest.approx(1.0)


def test_cli_eval_run_with_repair_flag_end_to_end(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    suite_file = tmp_path / "repair_cli_suite.jsonl"
    task_data = {
        "task_id": "t_cli_rep_1",
        "track": "math_stats",
        "grader": "numeric_symbolic",
        "prompt": "Compute 3 * 9.",
        "expected": {"answer": 27},
        "reference_solution": "27",
    }
    suite_file.write_text(json.dumps(task_data) + "\n", encoding="utf-8")

    seen_prompts: list[str] = []

    class _RepairableMockProvider(BaseProvider):
        def __init__(self, mid: str = "mock-repair-cli") -> None:
            self._mid = mid

        @property
        def model_id(self) -> str:
            return self._mid

        async def generate(
            self,
            prompt: str,
            *,
            task_id: str,
            trial_index: int = 0,
            temperature: float = 0.0,
            timeout_sec: float = 60.0,
            stream: bool = True,
            max_tokens: int | None = None,
        ) -> ModelResponse:
            del temperature, timeout_sec, max_tokens
            seen_prompts.append(prompt)
            ans = "27" if "DETERMINISTIC SELF-REPAIR" in prompt else "0"
            return ModelResponse(
                task_id=task_id,
                model_id=self._mid,
                trial_index=trial_index,
                raw_text=ans,
                streamed=stream,
                ttft_ms=5.0,
                total_latency_ms=15.0,
                usage=TokenUsage(input_tokens=12, output_tokens=4),
                estimated_usd_cost=0.001,
            )

    prov_mod = ModuleType("llm_eval.providers")
    prov_mod.create_provider = lambda mid: _RepairableMockProvider(mid)  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "llm_eval.providers", prov_mod)

    db_path = tmp_path / "cli_with_repair.db"
    jsonl_path = tmp_path / "cli_with_repair.jsonl"
    res = runner.invoke(
        app,
        [
            "run",
            "--suite",
            str(suite_file),
            "-m",
            "mock-repair-cli",
            "--trials",
            "1",
            "--temperature",
            "0.0",
            "--max-concurrency",
            "2",
            "--db",
            str(db_path),
            "--output-jsonl",
            str(jsonl_path),
            "--with-repair",
        ],
    )
    assert res.exit_code == 0, res.output
    assert "pass@1_repair" in res.output
    assert "+100.0pp" in res.output
    assert len(seen_prompts) == 2
    assert "27" not in seen_prompts[1]  # Ground-truth answer never leaked into repair prompt
    exported = [json.loads(line) for line in jsonl_path.read_text(encoding="utf-8").splitlines()]
    assert len(exported) == 1
    assert exported[0]["repair_attempted"] is True
    assert exported[0]["repair_passed"] is True
