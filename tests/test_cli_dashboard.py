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
    return TrialRecord(run_id=run_id, track=track, response=resp, grade=grade)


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
