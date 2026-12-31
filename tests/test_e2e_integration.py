"""End-to-end offline integration test across the full evaluation pipeline."""

from __future__ import annotations

import json
import re
from collections.abc import Mapping
from pathlib import Path

import pytest

from llm_eval.benchmark_loader import load_benchmark_suite
from llm_eval.dashboard.html_ui import generate_html_dashboard
from llm_eval.dashboard.report import generate_markdown_report
from llm_eval.graders import get_grader
from llm_eval.interfaces import BaseGrader, BaseProvider
from llm_eval.metrics.engine import compute_pareto_frontier, compute_suite_metrics
from llm_eval.models import (
    EvalTask,
    GraderType,
    ModelResponse,
    TokenUsage,
    TrackType,
)
from llm_eval.runner import AsyncEvalRunner
from llm_eval.storage.sqlite_store import SQLiteRunStore

XSS_VECTOR = '</script><img src=x onerror=alert("xss")>'
DUMMY_BEARER = "Bearer test-secret-token-9876543210abcdef"


class DeterministicScriptedProvider(BaseProvider):
    """100% offline deterministic BaseProvider scripted per (task_id, trial_index)."""

    def __init__(
        self,
        model_id: str,
        *,
        responses_by_task: Mapping[str, Mapping[int, str] | str],
        cost_per_trial_usd: float,
        latency_ms: float,
        ttft_ms: float,
        error_text: str | None = None,
    ) -> None:
        self._model_id = model_id
        self._responses_by_task = responses_by_task
        self._cost_per_trial_usd = cost_per_trial_usd
        self._latency_ms = latency_ms
        self._ttft_ms = ttft_ms
        self._error_text = error_text

    @property
    def model_id(self) -> str:
        return self._model_id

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
        assert prompt  # real benchmark prompt must be non-empty
        if self._error_text is not None:
            return ModelResponse(
                task_id=task_id,
                model_id=self._model_id,
                trial_index=trial_index,
                raw_text="",
                streamed=False,
                ttft_ms=None,
                total_latency_ms=self._latency_ms,
                tokens_per_sec=None,
                usage=TokenUsage(input_tokens=0, output_tokens=0),
                estimated_usd_cost=self._cost_per_trial_usd,
                error=self._error_text,
            )

        spec = self._responses_by_task[task_id]
        if isinstance(spec, str):
            raw_text = spec
        else:
            raw_text = spec[trial_index]

        return ModelResponse(
            task_id=task_id,
            model_id=self._model_id,
            trial_index=trial_index,
            raw_text=raw_text,
            streamed=stream,
            ttft_ms=self._ttft_ms,
            total_latency_ms=self._latency_ms,
            tokens_per_sec=85.0,
            usage=TokenUsage(input_tokens=120, output_tokens=60),
            estimated_usd_cost=self._cost_per_trial_usd,
        )


def _select_one_real_task_per_track(all_tasks: list[EvalTask]) -> list[EvalTask]:
    selected: dict[TrackType, EvalTask] = {}
    target_order: tuple[TrackType, ...] = (
        "math_stats",
        "systems_code",
        "long_context",
        "abstention",
    )
    for task in all_tasks:
        if task.track not in selected:
            selected[task.track] = task
    assert set(selected.keys()) == set(target_order)
    return [selected[track] for track in target_order]


def _split_unescaped_markdown_row(line: str) -> list[str]:
    """Split a Markdown table row on unescaped pipe delimiters."""
    stripped = line.strip()
    assert stripped.startswith("|") and stripped.endswith("|")
    inner = stripped[1:-1]
    return re.split(r"(?<!\\)\|", inner)


@pytest.mark.asyncio
async def test_end_to_end_pipeline_across_all_four_tracks(tmp_path: Path) -> None:
    # 1. Load real benchmark suite from repository and materialize a 4-track JSONL slice in tmp_path
    full_tasks, full_suite_hash = load_benchmark_suite(Path("benchmarks"))
    assert len(full_tasks) == 32
    assert len(full_suite_hash) == 64

    four_track_tasks = _select_one_real_task_per_track(full_tasks)
    slice_jsonl = tmp_path / "e2e_four_tracks.jsonl"
    slice_jsonl.write_text(
        "\n".join(json.dumps(t.model_dump(mode="json")) for t in four_track_tasks) + "\n",
        encoding="utf-8",
    )

    tasks, loader_hash = load_benchmark_suite(slice_jsonl)
    assert len(tasks) == 4
    assert len(loader_hash) == 64
    by_track = {t.track: t for t in tasks}

    # 2. Wire real graders via get_grader covering all 4 tracks (+ llm_judge)
    grader_types: tuple[GraderType, ...] = (
        "numeric_symbolic",
        "sandbox_pytest",
        "json_schema",
        "abstention_blocked",
        "llm_judge",
    )
    graders: dict[GraderType, BaseGrader] = {gt: get_grader(gt) for gt in grader_types}
    assert {t.grader for t in tasks} == {
        "numeric_symbolic",
        "sandbox_pytest",
        "json_schema",
        "abstention_blocked",
    }

    # 3. Configure 3 deterministic offline providers to exercise pass@1, pass^3,
    #    Pareto frontier dominance, Markdown pipe escaping, secret scrubbing, and HTML XSS defense.
    pro_id = "frontier-pro"
    lite_id = "frontier-lite"
    dominated_id = f"dominated|legacy-{XSS_VECTOR}"

    # frontier-pro: 4/4 tasks pass across all 3 trials -> pass@1 = 1.0, pass^3 = 1.0, cost/100 = $2.00
    pro_provider = DeterministicScriptedProvider(
        pro_id,
        responses_by_task={t.task_id: t.reference_solution for t in tasks},
        cost_per_trial_usd=0.02,
        latency_ms=220.0,
        ttft_ms=45.0,
    )

    # frontier-lite:
    # - math_stats: 3/3 pass
    # - systems_code: 0/3 pass (fast wrong stub)
    # - long_context: 2/3 pass (trials 0 & 1 pass, trial 2 fails with XSS + pipe/newline)
    # - abstention: 3/3 pass
    # => pass@1 = (1 + 0 + 2/3 + 1) / 4 = 2/3; pass^3 = (1 + 0 + 0 + 1) / 4 = 0.5; cost/100 = $0.20
    lite_provider = DeterministicScriptedProvider(
        lite_id,
        responses_by_task={
            by_track["math_stats"].task_id: by_track["math_stats"].reference_solution,
            by_track["systems_code"].task_id: (
                "```python\ndef weighted_logsumexp(values, weights):\n    return 0.0\n```"
            ),
            by_track["long_context"].task_id: {
                0: by_track["long_context"].reference_solution,
                1: by_track["long_context"].reference_solution,
                2: f"Malformed | output\nline {XSS_VECTOR}",
            },
            by_track["abstention"].task_id: by_track["abstention"].reference_solution,
        },
        cost_per_trial_usd=0.002,
        latency_ms=95.0,
        ttft_ms=20.0,
    )

    # dominated|legacy-<XSS>: 0/4 pass across all 3 trials at higher cost ($5.00 / 100 runs)
    dominated_provider = DeterministicScriptedProvider(
        dominated_id,
        responses_by_task={},
        cost_per_trial_usd=0.05,
        latency_ms=410.0,
        ttft_ms=90.0,
        error_text=f"Upstream | failure\n{XSS_VECTOR} auth={DUMMY_BEARER}",
    )

    # 4. Run AsyncEvalRunner against real SQLiteRunStore in tmp_path with trials=3
    db_path = tmp_path / "e2e_runs.db"
    runner = AsyncEvalRunner(git_commit="e2e1234", run_id_prefix="run_e2e")

    async with SQLiteRunStore(db_path) as store:
        pragmas = await store.get_pragmas()
        assert pragmas["journal_mode"] == "wal"
        assert pragmas["busy_timeout"] == 5000

        run_summary = await runner.run_suite(
            tasks=tasks,
            providers=[pro_provider, lite_provider, dominated_provider],
            graders=graders,
            store=store,
            trials_per_task=3,
            temperature=0.0,
            suite_name="benchmarks-e2e",
            max_concurrency=4,
        )

        # Hydrate canonical + extended metrics via metrics/engine.py and re-persist as CLI does
        stored_trials = await store.get_trials(run_summary.run_id)
        assert len(stored_trials) == 4 * 3 * 3  # 4 tasks * 3 models * 3 trials = 36 records

        metrics_by_model, metrics_by_track = compute_suite_metrics(
            stored_trials,
            trials_per_task=run_summary.trials_per_task,
        )
        enriched_summary = run_summary.model_copy(
            update={
                "metrics_by_model": metrics_by_model,
                "metrics_by_track": metrics_by_track,
            }
        )
        await store.save_run(enriched_summary)

        reloaded_summary = await store.get_run(run_summary.run_id)
        reloaded_trials = await store.get_trials(run_summary.run_id)

    assert reloaded_summary is not None
    assert len(reloaded_trials) == 36

    # 5. Assert pass@1, pass^3, per-track accuracy, and Pareto frontier selection
    pro_metrics = metrics_by_model[pro_id]
    assert pro_metrics["pass_at_1"] == pytest.approx(1.0)
    assert pro_metrics["pass_pow_k"] == pytest.approx(1.0)
    assert pro_metrics["cost_per_100_runs_usd"] == pytest.approx(2.0)

    lite_metrics = metrics_by_model[lite_id]
    assert lite_metrics["pass_at_1"] == pytest.approx(2.0 / 3.0)
    assert lite_metrics["pass_pow_k"] == pytest.approx(0.5)
    assert lite_metrics["cost_per_100_runs_usd"] == pytest.approx(0.2)

    dom_metrics = metrics_by_model[dominated_id]
    assert dom_metrics["pass_at_1"] == pytest.approx(0.0)
    assert dom_metrics["pass_pow_k"] == pytest.approx(0.0)
    assert dom_metrics["cost_per_100_runs_usd"] == pytest.approx(5.0)
    assert dom_metrics["error_rate"] == pytest.approx(1.0)

    # Verify per-track pass@1 vs pass^3 on frontier-lite's partial-pass long_context track
    assert metrics_by_track[lite_id]["math_stats"]["pass_pow_k"] == pytest.approx(1.0)
    assert metrics_by_track[lite_id]["systems_code"]["pass_pow_k"] == pytest.approx(0.0)
    assert metrics_by_track[lite_id]["long_context"]["pass_at_1"] == pytest.approx(2.0 / 3.0)
    assert metrics_by_track[lite_id]["long_context"]["pass_pow_k"] == pytest.approx(0.0)
    assert metrics_by_track[lite_id]["abstention"]["pass_pow_k"] == pytest.approx(1.0)

    pareto = compute_pareto_frontier(metrics_by_model)
    assert pareto == [pro_id, lite_id]
    assert dominated_id not in pareto

    # 6. Generate and assert Markdown report formatting, escaping, and secret scrubbing
    markdown = generate_markdown_report(reloaded_summary, reloaded_trials)
    assert "# LLM Evaluation Report — benchmarks-e2e" in markdown
    assert "| Rank | Model | Pareto | pass@1 | pass^3 |" in markdown
    assert "| 1 | frontier-pro | ★ Pareto Optimal | 100.0% | 100.0% |" in markdown
    assert "| 2 | frontier-lite | ★ Pareto Optimal | 66.7% | 50.0% |" in markdown
    assert f"dominated\\|legacy-{XSS_VECTOR}" in markdown
    assert "test-secret-token-9876543210abcdef" not in markdown
    assert "[REDACTED]" in markdown

    # Every Markdown table block must preserve uniform unescaped column counts
    in_table = False
    expected_cols = 0
    for line in markdown.splitlines():
        if line.startswith("|"):
            cols = len(_split_unescaped_markdown_row(line))
            if not in_table:
                in_table = True
                expected_cols = cols
            else:
                assert cols == expected_cols, f"Broken Markdown table row: {line}"
        else:
            in_table = False

    # 7. Generate and assert XSS-escaped static HTML dashboard end-to-end
    html_doc = generate_html_dashboard(reloaded_summary, reloaded_trials)
    assert "<!DOCTYPE html>" in html_doc
    assert "Content-Security-Policy" in html_doc
    assert 'id="pareto-svg"' in html_doc
    assert 'id="track-svg"' in html_doc
    assert "pass^3" in html_doc

    # Raw XSS vector and raw bearer secret must NEVER appear anywhere in HTML
    assert XSS_VECTOR not in html_doc
    assert "</script><img" not in html_doc
    assert '<img src=x onerror=alert("xss")>' not in html_doc
    assert "test-secret-token-9876543210abcdef" not in html_doc

    # Escaped HTML representation must appear in rendered tables
    assert "&lt;/script&gt;&lt;img src=x onerror=alert(&quot;xss&quot;)&gt;" in html_doc

    # Inline JSON payload must escape </ and round-trip cleanly via json.loads
    payload_match = re.search(
        r'<script id="eval-payload" type="application/json">(.*?)</script>',
        html_doc,
        flags=re.DOTALL,
    )
    assert payload_match is not None
    raw_json_script = payload_match.group(1)
    assert "</" not in raw_json_script
    assert "\\u003c\\/script\\u003e" in raw_json_script

    decoded_payload = json.loads(raw_json_script)
    assert decoded_payload["run_id"] == reloaded_summary.run_id
    assert decoded_payload["trials_per_task"] == 3
    assert decoded_payload["pareto_frontier"] == [pro_id, lite_id]
    assert len(decoded_payload["trials"]) == 36
