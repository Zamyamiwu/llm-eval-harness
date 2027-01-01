"""Typer CLI entrypoints for running, comparing, and reporting LLM evaluations."""

from __future__ import annotations

import asyncio
import importlib
import sys
from collections.abc import Callable, Sequence
from enum import StrEnum
from pathlib import Path
from typing import Annotated, Any

import typer
from rich.console import Console
from rich.table import Table

from llm_eval.benchmark_loader import load_benchmark_suite
from llm_eval.dashboard.html_ui import generate_html_dashboard
from llm_eval.dashboard.report import generate_markdown_report, resolve_effective_metrics
from llm_eval.interfaces import BaseGrader, BaseProvider, RunnerProtocol
from llm_eval.metrics.bayesian import (
    BayesAtNResult,
    bayes_at_n,
    bayes_at_n_from_trials,
    prob_superiority,
)
from llm_eval.metrics.engine import compute_pareto_frontier, compute_suite_metrics
from llm_eval.metrics.stats import (
    extract_task_cluster_map,
    paired_cluster_test_from_trials,
)
from llm_eval.models import (
    EvalTask,
    GraderType,
    ModelResponse,
    RunSummary,
    TokenUsage,
    TrialRecord,
    redact_secrets,
)
from llm_eval.storage.sqlite_store import SQLiteRunStore

app = typer.Typer(
    name="llm-eval",
    help="High-precision LLM evaluation harness across reasoning, systems, and safety tracks.",
    no_args_is_help=True,
)

run_app = typer.Typer(name="eval-run", help="Execute an evaluation benchmark suite.")
compare_app = typer.Typer(name="eval-compare", help="Compare two evaluation runs.")
report_app = typer.Typer(name="eval-report", help="Generate a Markdown evaluation report.")
dashboard_app = typer.Typer(name="eval-dashboard", help="Generate a static HTML dashboard.")


class CompareMethod(StrEnum):
    """Statistical estimation method for eval-compare."""

    CLASSIC = "classic"
    BAYES = "bayes"


def _make_console() -> Console:
    return Console(width=144, soft_wrap=True)


class _MockProvider(BaseProvider):
    """Fallback mock provider for zero-config CLI smoke tests."""

    def __init__(self, model_id: str = "mock") -> None:
        self._model_id = model_id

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
        return ModelResponse(
            task_id=task_id,
            model_id=self._model_id,
            trial_index=trial_index,
            raw_text="mock response",
            streamed=stream,
            ttft_ms=5.0,
            total_latency_ms=10.0,
            usage=TokenUsage(input_tokens=10, output_tokens=5),
            estimated_usd_cost=0.0,
        )


def _load_tasks(suite_path: Path) -> tuple[list[EvalTask], str]:
    """Load benchmark tasks from a JSONL file or directory via benchmark_loader."""
    return load_benchmark_suite(suite_path)


def _build_providers(model_ids: Sequence[str]) -> list[BaseProvider]:
    """Lazily instantiate providers from llm_eval.providers."""
    providers_mod = importlib.import_module("llm_eval.providers")

    loader: Callable[..., dict[str, Any]] | None = getattr(
        providers_mod,
        "load_models_config",
        None,
    )
    configs: dict[str, Any] = {}
    if loader is not None and Path("models.yaml").exists():
        try:
            configs = loader("models.yaml")
        except (OSError, ValueError, TypeError):
            configs = {}

    factory: Callable[..., BaseProvider] | None = None
    for factory_name in ("create_provider", "build_provider", "get_provider"):
        factory = getattr(providers_mod, factory_name, None)
        if factory is not None:
            break

    if factory is not None:
        providers: list[BaseProvider] = []
        for model_id in model_ids:
            if model_id in configs:
                cfg = configs[model_id]
                try:
                    providers.append(factory(cfg))
                except TypeError:
                    providers.append(factory(model_id))
            else:
                try:
                    providers.append(factory(model_id))
                except (TypeError, AttributeError):
                    mock_cls: type[BaseProvider] | None = getattr(
                        providers_mod,
                        "MockProvider",
                        None,
                    )
                    if mock_cls is not None and model_id.startswith("mock"):
                        providers.append(mock_cls())
                    elif model_id.startswith("mock"):
                        providers.append(_MockProvider(model_id))
                    else:
                        raise ValueError(
                            f"Model {model_id!r} not found in models configuration."
                        )
        return providers

    mock_cls = getattr(providers_mod, "MockProvider", None)
    if mock_cls is not None and all(m.startswith("mock") for m in model_ids):
        return [mock_cls() for _ in model_ids]

    if all(m.startswith("mock") for m in model_ids):
        return [_MockProvider(m) for m in model_ids]

    raise RuntimeError("No compatible provider factory found in llm_eval.providers")


def _build_graders(providers: Sequence[BaseProvider]) -> dict[GraderType, BaseGrader]:
    """Lazily instantiate graders from llm_eval.graders."""
    graders_mod = importlib.import_module("llm_eval.graders")
    judge_provider = providers[0] if providers else None

    for factory_name in ("get_default_graders", "build_default_graders", "create_graders"):
        factory: Callable[..., dict[GraderType, BaseGrader]] | None = getattr(
            graders_mod,
            factory_name,
            None,
        )
        if factory is not None:
            try:
                return factory(judge_provider=judge_provider)
            except TypeError:
                return factory()

    get_grader_fn: Callable[..., BaseGrader] | None = getattr(
        graders_mod,
        "get_grader",
        None,
    )
    if get_grader_fn is not None:
        canonical_types: list[GraderType] = [
            "numeric_symbolic",
            "sandbox_pytest",
            "json_schema",
            "abstention_blocked",
            "llm_judge",
        ]
        graders: dict[GraderType, BaseGrader] = {}
        for gt in canonical_types:
            try:
                graders[gt] = get_grader_fn(gt, judge_provider=judge_provider)
            except TypeError:
                graders[gt] = get_grader_fn(gt)
        return graders

    raise RuntimeError("No compatible grader factory found in llm_eval.graders")


def _build_runner(*, with_repair: bool = False) -> RunnerProtocol:
    """Lazily instantiate suite runner from llm_eval.runner."""
    runner_mod = importlib.import_module("llm_eval.runner")
    for attr_name in ("AsyncEvalRunner", "EvalRunner", "SuiteRunner", "create_runner"):
        candidate: Callable[..., RunnerProtocol] | None = getattr(runner_mod, attr_name, None)
        if candidate is not None:
            if with_repair:
                try:
                    return candidate(with_repair=True)
                except TypeError:
                    return candidate()
            return candidate()

    raise RuntimeError("No compatible RunnerProtocol implementation found in llm_eval.runner")


async def _execute_run_async(
    *,
    suite: Path,
    models: list[str],
    db: Path,
    trials: int,
    temperature: float,
    max_concurrency: int,
    output_jsonl: Path | None,
    with_repair: bool = False,
) -> tuple[RunSummary, list[TrialRecord]]:
    tasks, _suite_hash = _load_tasks(suite)
    providers = _build_providers(models)
    graders = _build_graders(providers)
    runner = _build_runner(with_repair=with_repair)

    async with SQLiteRunStore(db) as store:
        if with_repair:
            try:
                summary = await runner.run_suite(  # type: ignore[call-arg]
                    tasks=tasks,
                    providers=providers,
                    graders=graders,
                    store=store,
                    trials_per_task=trials,
                    temperature=temperature,
                    suite_name=suite.stem,
                    max_concurrency=max_concurrency,
                    with_repair=True,
                )
            except TypeError:
                summary = await runner.run_suite(
                    tasks=tasks,
                    providers=providers,
                    graders=graders,
                    store=store,
                    trials_per_task=trials,
                    temperature=temperature,
                    suite_name=suite.stem,
                    max_concurrency=max_concurrency,
                )
        else:
            summary = await runner.run_suite(
                tasks=tasks,
                providers=providers,
                graders=graders,
                store=store,
                trials_per_task=trials,
                temperature=temperature,
                suite_name=suite.stem,
                max_concurrency=max_concurrency,
            )
        trial_records = await store.get_trials(summary.run_id)
        if trial_records:
            by_model, by_track = compute_suite_metrics(
                trial_records,
                trials_per_task=summary.trials_per_task,
                include_repair=True if with_repair else None,
            )
            merged_by_model = {
                m: {**by_model.get(m, {}), **summary.metrics_by_model.get(m, {})}
                for m in set(by_model) | set(summary.metrics_by_model)
            }
            summary = summary.model_copy(
                update={
                    "metrics_by_model": merged_by_model,
                    "metrics_by_track": summary.metrics_by_track or by_track,
                }
            )
        await store.save_run(summary)
        if output_jsonl is not None:
            await store.export_jsonl(summary.run_id, output_jsonl)
        return (summary, trial_records)


def _fmt_signed_pct_delta(val_a: float, val_b: float) -> str:
    diff_pp = (val_b - val_a) * 100.0
    sign = "+" if diff_pp >= 0 else ""
    return f"{val_a * 100.0:.1f}% -> {val_b * 100.0:.1f}% ({sign}{diff_pp:.1f}pp)"


def _fmt_signed_ms_delta(val_a: float, val_b: float) -> str:
    diff = val_b - val_a
    sign = "+" if diff >= 0 else ""
    return f"{val_a:.1f} -> {val_b:.1f} ({sign}{diff:.1f}ms)"


def _fmt_signed_usd_delta(val_a: float, val_b: float) -> str:
    diff = val_b - val_a
    sign = "+" if diff >= 0 else "-"
    return f"${val_a:.4f} -> ${val_b:.4f} ({sign}${abs(diff):.4f})"


def _compute_paired_task_deltas(
    trials_a: Sequence[TrialRecord],
    trials_b: Sequence[TrialRecord],
) -> tuple[int, int, int]:
    """Return (improved_tasks, regressed_tasks, unchanged_tasks) across shared task IDs."""
    rates_a: dict[str, list[bool]] = {}
    rates_b: dict[str, list[bool]] = {}
    for rec in trials_a:
        rates_a.setdefault(rec.response.task_id, []).append(rec.grade.passed)
    for rec in trials_b:
        rates_b.setdefault(rec.response.task_id, []).append(rec.grade.passed)

    improved = 0
    regressed = 0
    unchanged = 0
    eps = 1e-12
    for task_id in sorted(set(rates_a) & set(rates_b)):
        avg_a = sum(1.0 for p in rates_a[task_id] if p) / len(rates_a[task_id])
        avg_b = sum(1.0 for p in rates_b[task_id] if p) / len(rates_b[task_id])
        if avg_b > avg_a + eps:
            improved += 1
        elif avg_b < avg_a - eps:
            regressed += 1
        else:
            unchanged += 1
    return (improved, regressed, unchanged)


@app.command("run")
@run_app.command()
def run_command(
    suite: Annotated[
        Path,
        typer.Option("--suite", "-s", help="Path to benchmark JSONL file or directory."),
    ] = Path("benchmarks/"),
    model: Annotated[
        list[str] | None,
        typer.Option("--model", "-m", help="Model identifier(s) to evaluate."),
    ] = None,
    db: Annotated[
        Path,
        typer.Option("--db", help="SQLite database path."),
    ] = Path("eval_runs.db"),
    trials: Annotated[
        int,
        typer.Option("--trials", "-k", min=1, help="Number of trials per task."),
    ] = 1,
    temperature: Annotated[
        float,
        typer.Option("--temperature", "-t", min=0.0, max=2.0, help="Sampling temperature."),
    ] = 0.0,
    max_concurrency: Annotated[
        int,
        typer.Option("--max-concurrency", min=1, help="Max concurrent model invocations."),
    ] = 8,
    output_jsonl: Annotated[
        Path | None,
        typer.Option("--output-jsonl", help="Optional path to export trial records as JSONL."),
    ] = None,
    with_repair: Annotated[
        bool,
        typer.Option(
            "--with-repair",
            help="Enable 1-turn deterministic self-repair on failed trials.",
        ),
    ] = False,
) -> None:
    """Run a benchmark evaluation suite and persist results to SQLite."""
    console = _make_console()
    selected_models = list(model) if model else ["mock"]
    try:
        summary, trial_records = asyncio.run(
            _execute_run_async(
                suite=suite,
                models=selected_models,
                db=db,
                trials=trials,
                temperature=temperature,
                max_concurrency=max_concurrency,
                output_jsonl=output_jsonl,
                with_repair=with_repair,
            )
        )
    except Exception as exc:
        console.print(f"[bold red]Run failed:[/bold red] {redact_secrets(str(exc))}")
        raise typer.Exit(code=1) from exc

    effective_by_model, _ = resolve_effective_metrics(summary, trial_records)
    pareto_set = set(compute_pareto_frontier(effective_by_model))
    show_repair = with_repair or any(
        "pass_at_1_repair" in m for m in effective_by_model.values()
    )

    table = Table(title=f"Evaluation Run Complete: {redact_secrets(summary.run_id)}")
    table.add_column("Model", style="cyan", no_wrap=True)
    table.add_column("Pareto")
    table.add_column("pass@1", justify="right")
    table.add_column(f"pass^{summary.trials_per_task}", justify="right")
    if show_repair:
        table.add_column("pass@1_repair", justify="right")
        table.add_column("Δ_repair", justify="right")
    table.add_column("Latency p50 (ms)", justify="right")
    table.add_column("Total Cost ($)", justify="right")
    table.add_column("Cost / 100 Runs ($)", justify="right")

    for model_id in summary.models:
        m = effective_by_model.get(model_id, {})
        row_cells: list[str] = [
            redact_secrets(model_id),
            "★" if model_id in pareto_set else "—",
            f"{m.get('pass_at_1', 0.0) * 100.0:.1f}%",
            f"{m.get('pass_pow_k', 0.0) * 100.0:.1f}%",
        ]
        if show_repair:
            p1_rep = m.get("pass_at_1_repair", m.get("pass_at_1", 0.0))
            d_rep = m.get("delta_repair", p1_rep - m.get("pass_at_1", 0.0))
            sign = "+" if d_rep >= 0.0 else ""
            row_cells.extend(
                [
                    f"{p1_rep * 100.0:.1f}%",
                    f"{sign}{d_rep * 100.0:.1f}pp",
                ]
            )
        row_cells.extend(
            [
                f"{m.get('latency_p50_ms', 0.0):.1f}",
                f"${m.get('total_usd_cost', 0.0):.4f}",
                f"${m.get('cost_per_100_runs_usd', 0.0):.4f}",
            ]
        )
        table.add_row(*row_cells)
    console.print(table)


def _resolve_bayes_posterior_for_run(
    summary: RunSummary,
    trials: Sequence[TrialRecord],
    model_id: str,
    fallback_metrics: dict[str, float],
) -> BayesAtNResult:
    model_trials = [rec for rec in trials if rec.response.model_id == model_id]
    if model_trials:
        return bayes_at_n_from_trials(
            model_trials,
            trials_per_task=summary.trials_per_task,
        )
    k = max(1, summary.trials_per_task)
    full_passes = min(
        summary.task_count,
        max(0, round(fallback_metrics.get("pass_pow_k", 0.0) * summary.task_count)),
    )
    synth_counts = [k] * full_passes + [0] * max(0, summary.task_count - full_passes)
    return bayes_at_n(synth_counts, k=k)


@app.command("compare")
@compare_app.command()
def compare_command(
    run_a: Annotated[str, typer.Argument(help="Baseline run ID.")],
    run_b: Annotated[str, typer.Argument(help="Candidate run ID.")],
    db: Annotated[
        Path,
        typer.Option("--db", help="SQLite database path."),
    ] = Path("eval_runs.db"),
    strict: Annotated[
        bool,
        typer.Option("--strict", help="Exit non-zero on suite_hash or temperature mismatch."),
    ] = False,
    paired: Annotated[
        bool,
        typer.Option(
            "--paired",
            help="Compute paired cluster-robust Δ, SE, 95% CI, and two-sided p-value.",
        ),
    ] = False,
    method: Annotated[
        CompareMethod,
        typer.Option(
            "--method",
            case_sensitive=False,
            help="Comparison statistical method: classic or bayes.",
        ),
    ] = CompareMethod.CLASSIC,
    suite: Annotated[
        Path | None,
        typer.Option(
            "--suite",
            "-s",
            help="Optional benchmark suite path to resolve task pair_id clusters.",
        ),
    ] = None,
) -> None:
    """Compare two evaluation runs and display Rich metric deltas."""
    console = _make_console()

    async def _fetch() -> tuple[
        RunSummary | None,
        RunSummary | None,
        list[TrialRecord],
        list[TrialRecord],
    ]:
        async with SQLiteRunStore(db) as store:
            sum_a = await store.get_run(run_a)
            sum_b = await store.get_run(run_b)
            tr_a = await store.get_trials(run_a) if sum_a is not None else []
            tr_b = await store.get_trials(run_b) if sum_b is not None else []
            return (sum_a, sum_b, tr_a, tr_b)

    summary_a, summary_b, trials_a, trials_b = asyncio.run(_fetch())
    if summary_a is None:
        console.print(f"[bold red]Error:[/bold red] Run not found: {redact_secrets(run_a)}")
        raise typer.Exit(code=1)
    if summary_b is None:
        console.print(f"[bold red]Error:[/bold red] Run not found: {redact_secrets(run_b)}")
        raise typer.Exit(code=1)

    mismatches: list[str] = []
    if summary_a.suite_hash != summary_b.suite_hash:
        mismatches.append(
            f"suite_hash ({summary_a.suite_hash} vs {summary_b.suite_hash})"
        )
    if abs(summary_a.temperature - summary_b.temperature) > 1e-9:
        mismatches.append(
            f"temperature ({summary_a.temperature:.2f} vs {summary_b.temperature:.2f})"
        )
    if mismatches:
        joined = ", ".join(mismatches)
        console.print(
            f"[bold yellow]Warning:[/bold yellow] Comparability mismatch: {redact_secrets(joined)}"
        )
        if strict:
            raise typer.Exit(code=1)

    metrics_a, tracks_a = resolve_effective_metrics(summary_a, trials_a)
    metrics_b, tracks_b = resolve_effective_metrics(summary_b, trials_b)

    shared_models = [m for m in metrics_a if m in metrics_b]
    pairs: list[tuple[str, str | None, str | None]] = []
    if shared_models:
        for m in shared_models:
            pairs.append((m, m, m))
        for m in metrics_a:
            if m not in shared_models:
                pairs.append((m, m, None))
        for m in metrics_b:
            if m not in shared_models:
                pairs.append((m, None, m))
    elif len(metrics_a) == 1 and len(metrics_b) == 1:
        only_a = next(iter(metrics_a))
        only_b = next(iter(metrics_b))
        pairs.append((f"{only_a} -> {only_b}", only_a, only_b))
    else:
        for m in metrics_a:
            pairs.append((m, m, None))
        for m in metrics_b:
            pairs.append((m, None, m))

    table = Table(
        title=(
            f"Run Comparison: {redact_secrets(summary_a.run_id)} -> "
            f"{redact_secrets(summary_b.run_id)}"
        )
    )
    table.add_column("Model", style="cyan")
    table.add_column("pass@1 (Δ)", justify="right")
    table.add_column("pass^k (Δ)", justify="right")
    table.add_column("Latency p50 (Δ)", justify="right")
    table.add_column("Total Cost (Δ)", justify="right")
    table.add_column("Cost / 100 Runs (Δ)", justify="right")

    for label, key_a, key_b in pairs:
        ma = metrics_a.get(key_a) if key_a is not None else None
        mb = metrics_b.get(key_b) if key_b is not None else None
        if ma is not None and mb is not None:
            table.add_row(
                redact_secrets(label),
                _fmt_signed_pct_delta(ma["pass_at_1"], mb["pass_at_1"]),
                _fmt_signed_pct_delta(ma["pass_pow_k"], mb["pass_pow_k"]),
                _fmt_signed_ms_delta(ma["latency_p50_ms"], mb["latency_p50_ms"]),
                _fmt_signed_usd_delta(ma["total_usd_cost"], mb["total_usd_cost"]),
                _fmt_signed_usd_delta(
                    ma["cost_per_100_runs_usd"],
                    mb["cost_per_100_runs_usd"],
                ),
            )
        elif ma is not None:
            table.add_row(
                redact_secrets(label),
                f"{ma['pass_at_1'] * 100.0:.1f}% -> —",
                f"{ma['pass_pow_k'] * 100.0:.1f}% -> —",
                f"{ma['latency_p50_ms']:.1f}ms -> —",
                f"${ma['total_usd_cost']:.4f} -> —",
                f"${ma['cost_per_100_runs_usd']:.4f} -> —",
            )
        elif mb is not None:
            table.add_row(
                redact_secrets(label),
                f"— -> {mb['pass_at_1'] * 100.0:.1f}%",
                f"— -> {mb['pass_pow_k'] * 100.0:.1f}%",
                f"— -> {mb['latency_p50_ms']:.1f}ms",
                f"— -> ${mb['total_usd_cost']:.4f}",
                f"— -> ${mb['cost_per_100_runs_usd']:.4f}",
            )

    console.print(table)

    if tracks_a and tracks_b:
        track_table = Table(title="Per-Track pass^k Deltas")
        track_table.add_column("Model", style="cyan")
        track_table.add_column("Track")
        track_table.add_column("pass^k (Δ)", justify="right")
        has_track_rows = False
        for label, key_a, key_b in pairs:
            if key_a is None or key_b is None:
                continue
            ta = tracks_a.get(key_a, {})
            tb = tracks_b.get(key_b, {})
            for track in sorted(set(ta) & set(tb)):
                has_track_rows = True
                track_table.add_row(
                    redact_secrets(label),
                    track,
                    _fmt_signed_pct_delta(
                        ta[track]["pass_pow_k"],
                        tb[track]["pass_pow_k"],
                    ),
                )
        if has_track_rows:
            console.print(track_table)

    if trials_a and trials_b:
        improved, regressed, unchanged = _compute_paired_task_deltas(trials_a, trials_b)
        console.print(
            f"Paired Tasks: +{improved} improved, -{regressed} regressed, {unchanged} unchanged"
        )

    comparable_pairs: list[tuple[str, str, str]] = [
        (lbl, ka, kb) for lbl, ka, kb in pairs if ka is not None and kb is not None
    ]
    if not comparable_pairs and metrics_a and metrics_b:
        comparable_pairs = [
            (f"{ma} -> {mb}", ma, mb) for ma in metrics_a for mb in metrics_b
        ]

    if paired and comparable_pairs:
        pair_ids: dict[str, str] | None = None
        if suite is not None:
            try:
                loaded_tasks, _ = _load_tasks(suite)
                pair_ids = extract_task_cluster_map(loaded_tasks)
            except Exception as exc:
                console.print(
                    f"[bold red]Error loading suite:[/bold red] {redact_secrets(str(exc))}"
                )
                raise typer.Exit(code=1) from exc

        paired_table = Table(title="Paired Cluster-Robust Comparison (B - A)")
        paired_table.add_column("Model", style="cyan")
        paired_table.add_column("Tasks / Clusters", justify="right")
        paired_table.add_column("Mean Δ (B - A)", justify="right")
        paired_table.add_column("Cluster SE", justify="right")
        paired_table.add_column("95% CI", justify="right")
        paired_table.add_column("t-stat", justify="right")
        paired_table.add_column("p-value", justify="right")

        for label, key_a, key_b in comparable_pairs:
            res = paired_cluster_test_from_trials(
                trials_b,
                trials_a,
                model_a=key_b,
                model_b=key_a,
                pair_ids=pair_ids,
            )
            delta_pp = res.mean_diff * 100.0
            se_pp = res.se * 100.0
            ci_lo_pp = res.ci_low * 100.0
            ci_hi_pp = res.ci_high * 100.0
            sign = "+" if delta_pp >= 0.0 else ""
            lo_sign = "+" if ci_lo_pp >= 0.0 else ""
            hi_sign = "+" if ci_hi_pp >= 0.0 else ""
            paired_table.add_row(
                redact_secrets(label),
                f"{res.n_tasks} / {res.n_clusters}",
                f"{sign}{delta_pp:.1f}pp",
                f"{se_pp:.1f}pp",
                f"[{lo_sign}{ci_lo_pp:.1f}pp, {hi_sign}{ci_hi_pp:.1f}pp]",
                f"{res.statistic:+.3f}",
                f"{res.p_value:.4f}",
            )
        console.print(paired_table)

    if method == CompareMethod.BAYES and comparable_pairs:
        bayes_table = Table(title="Bayesian Comparison (Closed-Form Dirichlet-Multinomial Bayes@N)")
        bayes_table.add_column("Model", style="cyan")
        bayes_table.add_column("Bayes@N A (95% CrI)", justify="right")
        bayes_table.add_column("Bayes@N B (95% CrI)", justify="right")
        bayes_table.add_column("Posterior Δ (B - A)", justify="right")
        bayes_table.add_column("P(θ_A > θ_B | Data)", justify="right")
        bayes_table.add_column("P(θ_B > θ_A | Data)", justify="right")

        for label, key_a, key_b in comparable_pairs:
            post_a = _resolve_bayes_posterior_for_run(
                summary_a,
                trials_a,
                key_a,
                metrics_a.get(key_a, {}),
            )
            post_b = _resolve_bayes_posterior_for_run(
                summary_b,
                trials_b,
                key_b,
                metrics_b.get(key_b, {}),
            )
            p_a_gt_b = prob_superiority(post_a, post_b)
            p_b_gt_a = 1.0 - p_a_gt_b
            post_diff_pp = (post_b.mean - post_a.mean) * 100.0
            diff_sign = "+" if post_diff_pp >= 0.0 else ""
            bayes_table.add_row(
                redact_secrets(label),
                (
                    f"{post_a.mean * 100.0:.1f}% "
                    f"[{post_a.ci_low * 100.0:.1f}%, {post_a.ci_high * 100.0:.1f}%]"
                ),
                (
                    f"{post_b.mean * 100.0:.1f}% "
                    f"[{post_b.ci_low * 100.0:.1f}%, {post_b.ci_high * 100.0:.1f}%]"
                ),
                f"{diff_sign}{post_diff_pp:.1f}pp",
                f"{p_a_gt_b * 100.0:.1f}% ({p_a_gt_b:.4f})",
                f"{p_b_gt_a * 100.0:.1f}% ({p_b_gt_a:.4f})",
            )
        console.print(bayes_table)


@app.command("report")
@report_app.command()
def report_command(
    run_id: Annotated[str, typer.Argument(help="Run ID to generate Markdown report for.")],
    db: Annotated[
        Path,
        typer.Option("--db", help="SQLite database path."),
    ] = Path("eval_runs.db"),
    output: Annotated[
        Path | None,
        typer.Option("--output", "-o", help="Optional output file path for Markdown report."),
    ] = None,
) -> None:
    """Generate a recruiter-ready Markdown leaderboard report for a run."""
    console = _make_console()

    async def _fetch() -> tuple[RunSummary | None, list[TrialRecord]]:
        async with SQLiteRunStore(db) as store:
            summary = await store.get_run(run_id)
            trials = await store.get_trials(run_id) if summary is not None else []
            return (summary, trials)

    summary, trials = asyncio.run(_fetch())
    if summary is None:
        console.print(f"[bold red]Error:[/bold red] Run not found: {redact_secrets(run_id)}")
        raise typer.Exit(code=1)

    markdown = generate_markdown_report(summary, trials)
    if output is not None:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(markdown, encoding="utf-8")
        console.print(f"Markdown report written to {output}")
    else:
        sys.stdout.write(markdown)


@app.command("dashboard")
@dashboard_app.command()
def dashboard_command(
    run_id: Annotated[str, typer.Argument(help="Run ID to generate HTML dashboard for.")],
    db: Annotated[
        Path,
        typer.Option("--db", help="SQLite database path."),
    ] = Path("eval_runs.db"),
    output: Annotated[
        Path | None,
        typer.Option("--output", "-o", help="Optional output file path for HTML dashboard."),
    ] = None,
) -> None:
    """Generate a self-contained static HTML dashboard for a run."""
    console = _make_console()

    async def _fetch() -> tuple[RunSummary | None, list[TrialRecord]]:
        async with SQLiteRunStore(db) as store:
            summary = await store.get_run(run_id)
            trials = await store.get_trials(run_id) if summary is not None else []
            return (summary, trials)

    summary, trials = asyncio.run(_fetch())
    if summary is None:
        console.print(f"[bold red]Error:[/bold red] Run not found: {redact_secrets(run_id)}")
        raise typer.Exit(code=1)

    html_doc = generate_html_dashboard(summary, trials)
    if output is not None:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(html_doc, encoding="utf-8")
        console.print(f"HTML dashboard written to {output}")
    else:
        sys.stdout.write(html_doc)


# Hidden hyphenated aliases on `app` for ergonomic direct invocation
app.command("eval-run", hidden=True)(run_command)
app.command("eval-compare", hidden=True)(compare_command)
app.command("eval-report", hidden=True)(report_command)
app.command("eval-dashboard", hidden=True)(dashboard_command)

_BINARY_DISPATCH: dict[str, typer.Typer] = {
    "eval-run": run_app,
    "eval-compare": compare_app,
    "eval-report": report_app,
    "eval-dashboard": dashboard_app,
}


def main(argv: Sequence[str] | None = None) -> None:
    """Unified console-script entrypoint dispatching based on invoked binary name."""
    prog_name = Path(sys.argv[0]).name
    args = list(sys.argv[1:] if argv is None else argv)

    target_single_app = _BINARY_DISPATCH.get(prog_name)
    if target_single_app is not None:
        subcmd_name = prog_name.removeprefix("eval-")
        if args and args[0] in (subcmd_name, prog_name):
            args = args[1:]
        target_single_app(args=args, prog_name=prog_name)
        return

    app(args=args)
