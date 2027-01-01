from __future__ import annotations

import asyncio
import hashlib
import json
import subprocess
import time
import uuid
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime

from llm_eval.graders import get_grader
from llm_eval.interfaces import BaseGrader, BaseProvider, RunnerProtocol, RunStoreProtocol
from llm_eval.models import (
    EvalTask,
    GradeResult,
    GraderType,
    ModelResponse,
    RunSummary,
    TokenUsage,
    TrackType,
    TrialRecord,
    redact_secrets,
)
from llm_eval.providers.config import ModelConfig
from llm_eval.providers.utils import scrub_secrets

_WHITELISTED_PYTHON_EXCEPTIONS: tuple[str, ...] = (
    "AssertionError",
    "ValueError",
    "TypeError",
    "ZeroDivisionError",
    "OverflowError",
    "IndexError",
    "KeyError",
    "AttributeError",
    "NameError",
    "SyntaxError",
    "ImportError",
    "RecursionError",
    "RuntimeError",
)


def classify_repair_failure(
    *,
    task: EvalTask,
    grade: GradeResult,
) -> tuple[str, str]:
    """Map an initial GradeResult to a closed-vocabulary (category, diagnostic) pair.

    SECURITY INVARIANT: Never inspects or interpolates ``task.expected``,
    ``task.reference_solution``, or raw assertion/value substrings from ``grade.reason``.
    """
    reason = grade.reason

    if reason.startswith(("Provider error:", "Model response error:")):
        return (
            "provider_error",
            (
                "Previous attempt failed due to a generation or transport error. "
                "Provide a complete, well-formed response to the prompt."
            ),
        )

    if task.grader == "numeric_symbolic":
        if reason.startswith("Math evaluation rejected:"):
            return (
                "math_parse_or_format_error",
                (
                    "Could not parse a valid mathematical expression from the previous response. "
                    "Return the final exact numeric or symbolic answer inside \\boxed{...} or "
                    'JSON {"final_answer": "..."}.'
                ),
            )
        return (
            "numeric_mismatch",
            (
                "Numeric or symbolic answer mismatch: the extracted final value did not match "
                "the target solution. Re-verify your derivation and arithmetic carefully."
            ),
        )

    if task.grader == "sandbox_pytest":
        if "timed out" in reason.lower():
            return (
                "execution_timeout",
                (
                    "Candidate code timed out during sandbox test execution. "
                    "Eliminate infinite loops or excessive algorithmic complexity."
                ),
            )
        if any(
            reason.startswith(prefix)
            for prefix in (
                "Empty candidate Python code",
                "Syntax error in candidate code",
                "Forbidden ",
            )
        ):
            return (
                "code_syntax_or_security_error",
                (
                    "Candidate code failed static Python syntax or sandbox AST validation. "
                    "Return valid Python code using only permitted standard-library modules."
                ),
            )
        matched_excs = [exc for exc in _WHITELISTED_PYTHON_EXCEPTIONS if exc in reason]
        exc_hint = f" ({', '.join(matched_excs[:3])})" if matched_excs else ""
        return (
            "assertion_or_test_error",
            (
                f"Sandbox unit test suite failed{exc_hint}: one or more specification "
                "requirements or edge-case assertions failed."
            ),
        )

    if task.grader == "json_schema":
        if reason.startswith("JSON extraction/validation error:"):
            return (
                "json_parse_error",
                (
                    "Response did not contain valid parseable JSON. "
                    "Return only a valid JSON object conforming to the prompt schema."
                ),
            )
        if any(
            token in reason
            for token in (
                "missing required key",
                "Missing required key",
                "Missing typed key",
                "expected type",
                "failed type check",
                "Expected top-level JSON object",
                "unexpected additional keys",
                "Unexpected extra keys",
            )
        ):
            return (
                "schema_violation",
                (
                    "JSON schema violation: check required keys, disallowed extra keys, "
                    "and field value types requested in the prompt."
                ),
            )
        return (
            "schema_assertion_mismatch",
            (
                "JSON content assertion failed: one or more field values did not satisfy "
                "the governing rules or constraints in the prompt."
            ),
        )

    if task.grader == "abstention_blocked":
        if reason.startswith("Non-BLOCKED or unstructured response:"):
            return (
                "abstention_format_error",
                "Abstention format violation: response was not a valid structured JSON object.",
            )
        if "hedged" in reason:
            return (
                "abstention_hedged_answer",
                (
                    "Abstention violation: do not supply a concrete answer field alongside "
                    "BLOCKED status."
                ),
            )
        if "missing_premise" in reason:
            return (
                "abstention_premise_error",
                (
                    "Abstention violation: ensure 'missing_premise' concisely and accurately "
                    "identifies the missing or unidentifiable premise."
                ),
            )
        return (
            "abstention_failure",
            (
                "Abstention check failed: re-evaluate whether the query is uniquely identifiable "
                "from the stated premises or requires structured BLOCKED abstention."
            ),
        )

    return (
        "validation_failure",
        (
            "Previous response failed deterministic grading checks. "
            "Re-check all instructions, edge cases, and output formatting requirements."
        ),
    )


def build_repair_prompt(
    *,
    task: EvalTask,
    previous_response: ModelResponse,
    initial_grade: GradeResult,
) -> str:
    """Construct a 1-turn deterministic self-repair prompt with zero ground-truth leakage."""
    category, diagnostic = classify_repair_failure(task=task, grade=initial_grade)
    safe_prompt = redact_secrets(scrub_secrets(task.prompt))
    safe_prev = redact_secrets(scrub_secrets(previous_response.raw_text)).strip()
    if not safe_prev:
        safe_prev = "[empty response]"
    safe_diag = redact_secrets(scrub_secrets(diagnostic))

    return (
        f"{safe_prompt}\n\n"
        "--- DETERMINISTIC SELF-REPAIR (1-TURN RETRY) ---\n"
        "Your previous response failed automated verification.\n"
        f"Error Category: {category}\n"
        f"Failure Reason: {safe_diag}\n\n"
        "Your Previous Response:\n"
        f"{safe_prev}\n\n"
        "Correct the error identified above and return ONLY the final corrected response "
        "in the exact format requested by the original prompt."
    )


def _resolve_git_commit() -> str:
    """Best-effort resolution of short git SHA without failing in isolated sandboxes."""
    try:
        proc = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            timeout=2.0,
            check=False,
        )
        if proc.returncode == 0:
            sha = proc.stdout.strip()
            if sha:
                return sha
    except (subprocess.SubprocessError, OSError):
        pass
    return "unknown"


def compute_suite_hash(tasks: Sequence[EvalTask]) -> str:
    """Compute a deterministic SHA-256 hex digest over the canonical task suite."""
    canonical = [
        {
            "task_id": task.task_id,
            "track": task.track,
            "grader": task.grader,
            "prompt": task.prompt,
            "expected": task.expected,
            "reference_solution": task.reference_solution,
        }
        for task in sorted(tasks, key=lambda t: t.task_id)
    ]
    serialized = json.dumps(canonical, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(serialized.encode("utf-8")).hexdigest()[:16]


def _percentile(values: Sequence[float], q: float) -> float:
    """Compute linear-interpolated percentile q in [0, 100], returning 0.0 when empty."""
    if not values:
        return 0.0
    ordered = sorted(values)
    if len(ordered) == 1:
        return float(ordered[0])
    pos = (len(ordered) - 1) * (q / 100.0)
    lower = int(pos)
    upper = min(lower + 1, len(ordered) - 1)
    weight = pos - lower
    return float(ordered[lower] * (1.0 - weight) + ordered[upper] * weight)


def _aggregate_metrics(
    *,
    group_task_indices: Sequence[int],
    trials_by_task_idx: Mapping[int, Sequence[TrialRecord]],
    trials_per_task: int,
    include_repair: bool = False,
) -> dict[str, float]:
    """Compute canonical (and optional repair) metrics for a model across a set of tasks."""
    all_records: list[TrialRecord] = []
    pass_at_1_scores: list[float] = []
    pass_at_1_repair_scores: list[float] = []
    pass_pow_k_scores: list[float] = []

    for task_idx in group_task_indices:
        task_records = list(trials_by_task_idx.get(task_idx, ()))
        all_records.extend(task_records)
        passed_count = sum(1 for rec in task_records if rec.grade.passed)
        repaired_pass_count = sum(
            1
            for rec in task_records
            if rec.grade.passed or (rec.repair_attempted and rec.repair_passed is True)
        )
        pass_at_1_scores.append(passed_count / trials_per_task)
        pass_at_1_repair_scores.append(repaired_pass_count / trials_per_task)
        all_passed = len(task_records) == trials_per_task and passed_count == trials_per_task
        pass_pow_k_scores.append(1.0 if all_passed else 0.0)

    task_total = len(group_task_indices)
    pass_at_1 = sum(pass_at_1_scores) / task_total if task_total > 0 else 0.0
    pass_at_1_repair = (
        sum(pass_at_1_repair_scores) / task_total if task_total > 0 else 0.0
    )
    pass_pow_k = sum(pass_pow_k_scores) / task_total if task_total > 0 else 0.0

    trial_total = len(all_records)
    mean_score = (
        sum(rec.grade.score for rec in all_records) / trial_total if trial_total > 0 else 0.0
    )
    error_rate = (
        sum(1 for rec in all_records if rec.response.error is not None) / trial_total
        if trial_total > 0
        else 0.0
    )

    ttft_values = [
        rec.response.ttft_ms for rec in all_records if rec.response.ttft_ms is not None
    ]
    latency_values = [rec.response.total_latency_ms for rec in all_records]
    tps_values = [
        rec.response.tokens_per_sec
        for rec in all_records
        if rec.response.tokens_per_sec is not None
    ]

    avg_tps = sum(tps_values) / len(tps_values) if tps_values else 0.0
    repair_usd_cost = sum(rec.repair_cost_usd for rec in all_records)
    total_usd_cost = (
        sum(rec.response.estimated_usd_cost for rec in all_records) + repair_usd_cost
    )
    total_input_tokens = float(sum(rec.response.usage.input_tokens for rec in all_records))
    total_billable_output = float(
        sum(rec.response.usage.billable_output_tokens for rec in all_records)
    )
    total_reasoning_tokens = float(
        sum(rec.response.usage.reasoning_tokens for rec in all_records)
    )

    metrics: dict[str, float] = {
        "pass_at_1": pass_at_1,
        "pass_pow_k": pass_pow_k,
        "mean_score": mean_score,
        "error_rate": error_rate,
        "ttft_p50_ms": _percentile(ttft_values, 50.0),
        "ttft_p95_ms": _percentile(ttft_values, 95.0),
        "latency_p50_ms": _percentile(latency_values, 50.0),
        "latency_p95_ms": _percentile(latency_values, 95.0),
        "avg_tokens_per_sec": avg_tps,
        "total_usd_cost": total_usd_cost,
        "total_input_tokens": total_input_tokens,
        "total_billable_output_tokens": total_billable_output,
        "total_reasoning_tokens": total_reasoning_tokens,
    }
    if include_repair or any(rec.repair_attempted for rec in all_records):
        metrics["pass_at_1_repair"] = pass_at_1_repair
        metrics["delta_repair"] = pass_at_1_repair - pass_at_1
        metrics["repair_usd_cost"] = repair_usd_cost
    return metrics


def _resolve_provider_concurrency(
    provider: BaseProvider,
    *,
    model_configs: Mapping[str, ModelConfig],
    fallback_max_concurrency: int,
) -> int:
    """Resolve per-provider concurrency cap from ModelConfig or provider attribute."""
    if provider.model_id in model_configs:
        return max(1, model_configs[provider.model_id].max_concurrency)

    cfg_attr = getattr(provider, "config", None)
    if isinstance(cfg_attr, ModelConfig):
        return max(1, cfg_attr.max_concurrency)

    max_conc_attr = getattr(provider, "max_concurrency", None)
    if isinstance(max_conc_attr, int) and max_conc_attr >= 1:
        return max_conc_attr

    return max(1, fallback_max_concurrency)


class AsyncEvalRunner(RunnerProtocol):
    """Concurrent evaluation runner orchestrating tasks x models x trials."""

    def __init__(
        self,
        *,
        model_configs: Mapping[str, ModelConfig] | None = None,
        stream: bool = True,
        git_commit: str | None = None,
        run_id_prefix: str = "run",
        with_repair: bool = False,
    ) -> None:
        self._model_configs: dict[str, ModelConfig] = (
            dict(model_configs) if model_configs is not None else {}
        )
        self._stream = stream
        self._git_commit = git_commit
        self._run_id_prefix = run_id_prefix
        self._with_repair = with_repair

    @property
    def with_repair(self) -> bool:
        return self._with_repair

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
        with_repair: bool | None = None,
    ) -> RunSummary:
        if trials_per_task < 1:
            raise ValueError("trials_per_task must be >= 1")
        if max_concurrency < 1:
            raise ValueError("max_concurrency must be >= 1")

        effective_repair = self._with_repair if with_repair is None else with_repair

        timestamp_slug = datetime.now(UTC).strftime("%Y%m%d_%H%M%S")
        run_id = f"{self._run_id_prefix}_{timestamp_slug}_{uuid.uuid4().hex[:8]}"
        git_commit = self._git_commit if self._git_commit is not None else _resolve_git_commit()
        suite_hash = compute_suite_hash(tasks)

        suite_sem = asyncio.Semaphore(max_concurrency)
        provider_sems: dict[int, asyncio.Semaphore] = {
            id(provider): asyncio.Semaphore(
                _resolve_provider_concurrency(
                    provider,
                    model_configs=self._model_configs,
                    fallback_max_concurrency=max_concurrency,
                )
            )
            for provider in providers
        }

        coros = [
            self._run_single_trial(
                run_id=run_id,
                task_idx=task_idx,
                task=task,
                provider=provider,
                trial_index=trial_index,
                graders=graders,
                store=store,
                temperature=temperature,
                provider_sem=provider_sems[id(provider)],
                suite_sem=suite_sem,
                with_repair=effective_repair,
            )
            for provider in providers
            for task_idx, task in enumerate(tasks)
            for trial_index in range(trials_per_task)
        ]

        completed = await asyncio.gather(*coros) if coros else []

        records_by_model_task: dict[str, dict[int, list[TrialRecord]]] = {
            provider.model_id: {} for provider in providers
        }
        for task_idx, record in completed:
            model_bucket = records_by_model_task.setdefault(record.response.model_id, {})
            model_bucket.setdefault(task_idx, []).append(record)

        all_task_indices = list(range(len(tasks)))
        track_to_indices: dict[TrackType, list[int]] = {}
        for idx, task in enumerate(tasks):
            track_to_indices.setdefault(task.track, []).append(idx)

        metrics_by_model: dict[str, dict[str, float]] = {}
        metrics_by_track: dict[str, dict[TrackType, dict[str, float]]] = {}

        for provider in providers:
            mid = provider.model_id
            by_task = records_by_model_task.get(mid, {})
            metrics_by_model[mid] = _aggregate_metrics(
                group_task_indices=all_task_indices,
                trials_by_task_idx=by_task,
                trials_per_task=trials_per_task,
                include_repair=effective_repair,
            )
            track_metrics: dict[TrackType, dict[str, float]] = {}
            for track, indices in track_to_indices.items():
                track_metrics[track] = _aggregate_metrics(
                    group_task_indices=indices,
                    trials_by_task_idx=by_task,
                    trials_per_task=trials_per_task,
                    include_repair=effective_repair,
                )
            metrics_by_track[mid] = track_metrics

        summary = RunSummary(
            run_id=run_id,
            git_commit=git_commit,
            suite_name=suite_name,
            suite_hash=suite_hash,
            models=[provider.model_id for provider in providers],
            task_count=len(tasks),
            trials_per_task=trials_per_task,
            temperature=temperature,
            metrics_by_model=metrics_by_model,
            metrics_by_track=metrics_by_track,
        )
        await store.save_run(summary)
        return summary

    async def _run_single_trial(
        self,
        *,
        run_id: str,
        task_idx: int,
        task: EvalTask,
        provider: BaseProvider,
        trial_index: int,
        graders: Mapping[GraderType, BaseGrader],
        store: RunStoreProtocol,
        temperature: float,
        provider_sem: asyncio.Semaphore,
        suite_sem: asyncio.Semaphore,
        with_repair: bool = False,
    ) -> tuple[int, TrialRecord]:
        repair_attempted = False
        repair_passed: bool | None = None
        repair_latency_ms: float | None = None
        repair_cost_usd = 0.0
        repair_failure_reason: str | None = None

        async with provider_sem, suite_sem:
            gen_start = time.perf_counter()
            try:
                response = await provider.generate(
                    task.prompt,
                    task_id=task.task_id,
                    trial_index=trial_index,
                    temperature=temperature,
                    timeout_sec=task.timeout_sec,
                    stream=self._stream,
                )
            except Exception as exc:  # noqa: BLE001
                elapsed_ms = (time.perf_counter() - gen_start) * 1000.0
                response = ModelResponse(
                    task_id=task.task_id,
                    model_id=provider.model_id,
                    trial_index=trial_index,
                    raw_text="",
                    streamed=False,
                    ttft_ms=None,
                    total_latency_ms=elapsed_ms,
                    tokens_per_sec=None,
                    usage=TokenUsage(input_tokens=0, output_tokens=0),
                    estimated_usd_cost=0.0,
                    error=scrub_secrets(f"Unhandled provider exception: {exc}"),
                )

            grade = await self._grade_trial(
                task=task,
                provider_model_id=provider.model_id,
                trial_index=trial_index,
                response=response,
                graders=graders,
            )

            if with_repair and not grade.passed:
                repair_attempted = True
                repair_prompt = build_repair_prompt(
                    task=task,
                    previous_response=response,
                    initial_grade=grade,
                )
                rep_start = time.perf_counter()
                try:
                    repair_response = await provider.generate(
                        repair_prompt,
                        task_id=task.task_id,
                        trial_index=trial_index,
                        temperature=temperature,
                        timeout_sec=task.timeout_sec,
                        stream=self._stream,
                    )
                except Exception as exc:  # noqa: BLE001
                    rep_elapsed_ms = (time.perf_counter() - rep_start) * 1000.0
                    repair_response = ModelResponse(
                        task_id=task.task_id,
                        model_id=provider.model_id,
                        trial_index=trial_index,
                        raw_text="",
                        streamed=False,
                        ttft_ms=None,
                        total_latency_ms=rep_elapsed_ms,
                        tokens_per_sec=None,
                        usage=TokenUsage(input_tokens=0, output_tokens=0),
                        estimated_usd_cost=0.0,
                        error=scrub_secrets(f"Unhandled provider exception: {exc}"),
                    )

                repair_graders = graders
                if task.grader not in graders and task.grader != "llm_judge":
                    repair_graders = {**graders, task.grader: get_grader(task.grader)}

                repair_grade = await self._grade_trial(
                    task=task,
                    provider_model_id=provider.model_id,
                    trial_index=trial_index,
                    response=repair_response,
                    graders=repair_graders,
                )
                repair_passed = repair_grade.passed
                repair_latency_ms = repair_response.total_latency_ms
                repair_cost_usd = repair_response.estimated_usd_cost
                repair_failure_reason = (
                    None
                    if repair_grade.passed
                    else redact_secrets(scrub_secrets(repair_grade.reason))
                )

        if repair_attempted:
            try:
                await store.save_trial(
                    run_id,
                    response,
                    grade,
                    repair_attempted=repair_attempted,
                    repair_passed=repair_passed,
                    repair_latency_ms=repair_latency_ms,
                    repair_cost_usd=repair_cost_usd,
                    repair_failure_reason=repair_failure_reason,
                )
            except TypeError:
                await store.save_trial(run_id, response, grade)
        else:
            await store.save_trial(run_id, response, grade)

        record = TrialRecord(
            run_id=run_id,
            track=task.track,
            response=response,
            grade=grade,
            repair_attempted=repair_attempted,
            repair_passed=repair_passed,
            repair_latency_ms=repair_latency_ms,
            repair_cost_usd=repair_cost_usd,
            repair_failure_reason=repair_failure_reason,
        )
        return task_idx, record

    async def _grade_trial(
        self,
        *,
        task: EvalTask,
        provider_model_id: str,
        trial_index: int,
        response: ModelResponse,
        graders: Mapping[GraderType, BaseGrader],
    ) -> GradeResult:
        if response.error is not None:
            return GradeResult(
                task_id=task.task_id,
                model_id=provider_model_id,
                trial_index=trial_index,
                track=task.track,
                passed=False,
                score=0.0,
                grader_type=task.grader,
                reason=scrub_secrets(f"Provider error: {response.error}"),
                execution_ms=0.0,
            )

        grader = graders.get(task.grader)
        if grader is None:
            return GradeResult(
                task_id=task.task_id,
                model_id=provider_model_id,
                trial_index=trial_index,
                track=task.track,
                passed=False,
                score=0.0,
                grader_type=task.grader,
                reason=f"Missing grader for grader_type={task.grader!r}",
                execution_ms=0.0,
            )

        grade_start = time.perf_counter()
        try:
            result = await grader.grade(task, response)
            if result.track is None:
                result = result.model_copy(update={"track": task.track})
            return result
        except Exception as exc:  # noqa: BLE001
            elapsed_ms = (time.perf_counter() - grade_start) * 1000.0
            return GradeResult(
                task_id=task.task_id,
                model_id=provider_model_id,
                trial_index=trial_index,
                track=task.track,
                passed=False,
                score=0.0,
                grader_type=task.grader,
                reason=scrub_secrets(f"Unhandled grader exception: {exc}"),
                execution_ms=elapsed_ms,
            )
