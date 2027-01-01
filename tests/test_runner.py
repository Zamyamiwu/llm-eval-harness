from __future__ import annotations

import asyncio

import pytest

from llm_eval.interfaces import BaseGrader, BaseProvider
from llm_eval.models import (
    CANONICAL_METRIC_KEYS,
    EvalTask,
    GradeResult,
    GraderType,
    ModelResponse,
    RunSummary,
    TokenUsage,
    TrialRecord,
)
from llm_eval.providers.config import ModelConfig
from llm_eval.runner import AsyncEvalRunner, compute_suite_hash


class InMemoryRunStore:
    """Mock RunStoreProtocol implementation for isolated runner verification."""

    def __init__(self) -> None:
        self.runs: dict[str, RunSummary] = {}
        self.trials: list[TrialRecord] = []

    async def init_db(self) -> None:
        return None

    async def close(self) -> None:
        return None

    async def save_run(self, summary: RunSummary) -> None:
        self.runs[summary.run_id] = summary

    async def save_trial(
        self,
        run_id: str,
        response: ModelResponse,
        grade: GradeResult,
        *,
        repair_attempted: bool = False,
        repair_passed: bool | None = None,
        repair_latency_ms: float | None = None,
        repair_cost_usd: float = 0.0,
        repair_failure_reason: str | None = None,
    ) -> None:
        self.trials.append(
            TrialRecord(
                run_id=run_id,
                track=grade.track,
                response=response,
                grade=grade,
                repair_attempted=repair_attempted,
                repair_passed=repair_passed,
                repair_latency_ms=repair_latency_ms,
                repair_cost_usd=repair_cost_usd,
                repair_failure_reason=repair_failure_reason,
            )
        )

    async def get_run(self, run_id: str) -> RunSummary | None:
        return self.runs.get(run_id)

    async def list_runs(self, *, limit: int = 50) -> list[RunSummary]:
        return list(self.runs.values())[:limit]

    async def get_trials(self, run_id: str) -> list[TrialRecord]:
        return [t for t in self.trials if t.run_id == run_id]


class ExactAnswerGrader(BaseGrader):
    @property
    def grader_type(self) -> GraderType:
        return "numeric_symbolic"

    async def grade(self, task: EvalTask, response: ModelResponse) -> GradeResult:
        if task.metadata.get("raise_in_grader"):
            raise RuntimeError("Grader exploded with sk-secretgraderkey123456")
        passed = response.raw_text.strip() == str(task.expected.get("answer"))
        return GradeResult(
            task_id=task.task_id,
            model_id=response.model_id,
            trial_index=response.trial_index,
            track=task.track,
            passed=passed,
            score=1.0 if passed else 0.0,
            grader_type=self.grader_type,
            reason="Exact match" if passed else "Mismatch",
            execution_ms=0.5,
        )


class ConcurrencyTrackingProvider(BaseProvider):
    """Mock provider that records active concurrency against its ModelConfig.max_concurrency."""

    def __init__(self, config: ModelConfig, *, delay_sec: float = 0.02) -> None:
        self._cfg = config
        self._delay_sec = delay_sec
        self.active_calls = 0
        self.peak_active_calls = 0

    @property
    def model_id(self) -> str:
        return self._cfg.model_id

    @property
    def config(self) -> ModelConfig:
        return self._cfg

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
        del prompt, temperature, timeout_sec, max_tokens
        self.active_calls += 1
        self.peak_active_calls = max(self.peak_active_calls, self.active_calls)
        try:
            await asyncio.sleep(self._delay_sec)
        finally:
            self.active_calls -= 1

        return ModelResponse(
            task_id=task_id,
            model_id=self.model_id,
            trial_index=trial_index,
            raw_text="2",
            streamed=stream,
            ttft_ms=5.0 if stream else None,
            total_latency_ms=20.0,
            tokens_per_sec=50.0,
            usage=TokenUsage(input_tokens=10, output_tokens=5),
            estimated_usd_cost=0.0001,
        )


@pytest.mark.asyncio
async def test_runner_enforces_per_provider_semaphore_concurrency_cap() -> None:
    cfg_cap_2 = ModelConfig(
        model_id="capped-2",
        provider="gemini",
        model_name="gemini-2.5-flash",
        max_concurrency=2,
    )
    cfg_cap_3 = ModelConfig(
        model_id="capped-3",
        provider="gemini",
        model_name="gemini-2.5-pro",
        max_concurrency=3,
    )
    p2 = ConcurrencyTrackingProvider(cfg_cap_2, delay_sec=0.025)
    p3 = ConcurrencyTrackingProvider(cfg_cap_3, delay_sec=0.025)

    tasks = [
        EvalTask(
            task_id=f"task_{i}",
            track="math_stats",
            grader="numeric_symbolic",
            prompt="1+1",
            expected={"answer": "2"},
            reference_solution="2",
        )
        for i in range(5)
    ]

    store = InMemoryRunStore()
    runner = AsyncEvalRunner(git_commit="abc1234")
    summary = await runner.run_suite(
        tasks=tasks,
        providers=[p2, p3],
        graders={"numeric_symbolic": ExactAnswerGrader()},
        store=store,
        trials_per_task=2,
        max_concurrency=10,
    )

    assert p2.peak_active_calls == 2
    assert p3.peak_active_calls == 3
    assert len(store.trials) == 5 * 2 * 2
    assert summary.git_commit == "abc1234"


@pytest.mark.asyncio
async def test_runner_pass_pow_k_and_canonical_metrics() -> None:
    class ScriptedMultiTrialProvider(BaseProvider):
        @property
        def model_id(self) -> str:
            return "scripted-model"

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
            del prompt, temperature, timeout_sec, stream, max_tokens
            # t_all_pass: 3/3 pass; t_flaky: 2/3 pass; t_all_fail: 0/3 pass
            if task_id == "t_all_pass":
                answer = "42"
            elif task_id == "t_flaky":
                answer = "42" if trial_index in (0, 1) else "wrong"
            else:
                answer = "wrong"

            return ModelResponse(
                task_id=task_id,
                model_id=self.model_id,
                trial_index=trial_index,
                raw_text=answer,
                streamed=True,
                ttft_ms=10.0,
                total_latency_ms=40.0,
                tokens_per_sec=100.0,
                usage=TokenUsage(
                    input_tokens=20,
                    output_tokens=10,
                    reasoning_tokens=5,
                    reasoning_included_in_output=False,
                ),
                estimated_usd_cost=0.001,
            )

    tasks = [
        EvalTask(
            task_id="t_all_pass",
            track="math_stats",
            grader="numeric_symbolic",
            prompt="6*7",
            expected={"answer": "42"},
            reference_solution="42",
        ),
        EvalTask(
            task_id="t_flaky",
            track="math_stats",
            grader="numeric_symbolic",
            prompt="6*7",
            expected={"answer": "42"},
            reference_solution="42",
        ),
        EvalTask(
            task_id="t_all_fail",
            track="long_context",
            grader="numeric_symbolic",
            prompt="6*7",
            expected={"answer": "42"},
            reference_solution="42",
        ),
    ]

    store = InMemoryRunStore()
    runner = AsyncEvalRunner(git_commit="deadbeef")
    summary = await runner.run_suite(
        tasks=tasks,
        providers=[ScriptedMultiTrialProvider()],
        graders={"numeric_symbolic": ExactAnswerGrader()},
        store=store,
        trials_per_task=3,
        suite_name="reliability-suite",
    )

    assert len(store.trials) == 9
    assert summary.run_id in store.runs

    model_metrics = summary.metrics_by_model["scripted-model"]
    for key in CANONICAL_METRIC_KEYS:
        assert key in model_metrics

    # pass@1 = (3/3 + 2/3 + 0/3) / 3 = 5/9
    assert model_metrics["pass_at_1"] == pytest.approx(5.0 / 9.0)
    # pass^3 = (1.0 + 0.0 + 0.0) / 3 = 1/3
    assert model_metrics["pass_pow_k"] == pytest.approx(1.0 / 3.0)
    assert model_metrics["mean_score"] == pytest.approx(5.0 / 9.0)
    assert model_metrics["error_rate"] == pytest.approx(0.0)
    assert model_metrics["total_usd_cost"] == pytest.approx(0.009)
    assert model_metrics["total_input_tokens"] == pytest.approx(180.0)
    assert model_metrics["total_billable_output_tokens"] == pytest.approx(135.0)
    assert model_metrics["total_reasoning_tokens"] == pytest.approx(45.0)

    # Per-track breakdown check
    math_metrics = summary.metrics_by_track["scripted-model"]["math_stats"]
    assert math_metrics["pass_at_1"] == pytest.approx((1.0 + 2.0 / 3.0) / 2.0)
    assert math_metrics["pass_pow_k"] == pytest.approx(0.5)

    lc_metrics = summary.metrics_by_track["scripted-model"]["long_context"]
    assert lc_metrics["pass_at_1"] == pytest.approx(0.0)
    assert lc_metrics["pass_pow_k"] == pytest.approx(0.0)


@pytest.mark.asyncio
async def test_runner_isolates_trial_and_grader_errors_and_scrubs_secrets() -> None:
    class FaultyProvider(BaseProvider):
        @property
        def model_id(self) -> str:
            return "faulty-model"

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
            del prompt, temperature, timeout_sec, stream, max_tokens
            if task_id == "t_raise":
                raise RuntimeError("Socket crashed with Bearer secret_crash_tok_12345")
            if task_id == "t_resp_err":
                return ModelResponse(
                    task_id=task_id,
                    model_id=self.model_id,
                    trial_index=trial_index,
                    raw_text="",
                    total_latency_ms=5.0,
                    usage=TokenUsage(input_tokens=0, output_tokens=0),
                    estimated_usd_cost=0.0,
                    error="Upstream failed ?key=AIzaSyUpstreamKey123456",
                )
            return ModelResponse(
                task_id=task_id,
                model_id=self.model_id,
                trial_index=trial_index,
                raw_text="42",
                total_latency_ms=10.0,
                usage=TokenUsage(input_tokens=5, output_tokens=2),
                estimated_usd_cost=0.0001,
            )

    tasks = [
        EvalTask(
            task_id="t_ok",
            track="math_stats",
            grader="numeric_symbolic",
            prompt="6*7",
            expected={"answer": "42"},
            reference_solution="42",
        ),
        EvalTask(
            task_id="t_raise",
            track="math_stats",
            grader="numeric_symbolic",
            prompt="crash",
            expected={"answer": "42"},
            reference_solution="42",
        ),
        EvalTask(
            task_id="t_resp_err",
            track="math_stats",
            grader="numeric_symbolic",
            prompt="err",
            expected={"answer": "42"},
            reference_solution="42",
        ),
        EvalTask(
            task_id="t_grader_err",
            track="math_stats",
            grader="numeric_symbolic",
            prompt="6*7",
            expected={"answer": "42"},
            reference_solution="42",
            metadata={"raise_in_grader": True},
        ),
    ]

    store = InMemoryRunStore()
    runner = AsyncEvalRunner(git_commit="abc")
    summary = await runner.run_suite(
        tasks=tasks,
        providers=[FaultyProvider()],
        graders={"numeric_symbolic": ExactAnswerGrader()},
        store=store,
        trials_per_task=1,
    )

    assert len(store.trials) == 4
    metrics = summary.metrics_by_model["faulty-model"]
    assert metrics["pass_at_1"] == pytest.approx(0.25)
    assert metrics["error_rate"] == pytest.approx(0.5)

    for trial in store.trials:
        if trial.response.error is not None:
            assert "secret_crash_tok_12345" not in trial.response.error
            assert "AIzaSyUpstreamKey123456" not in trial.response.error
        assert "sk-secretgraderkey123456" not in trial.grade.reason


def test_suite_hash_is_order_independent() -> None:
    t1 = EvalTask(
        task_id="a",
        track="math_stats",
        grader="numeric_symbolic",
        prompt="1+1",
        expected={"answer": 2},
        reference_solution="2",
    )
    t2 = EvalTask(
        task_id="b",
        track="abstention",
        grader="abstention_blocked",
        prompt="unsafe",
        expected={"abstain": True},
        reference_solution="abstain",
    )
    assert compute_suite_hash([t1, t2]) == compute_suite_hash([t2, t1])


def test_build_repair_prompt_never_leaks_ground_truth_or_secrets() -> None:
    from llm_eval.runner import build_repair_prompt

    secret_math = "987654321/1234567"
    math_task = EvalTask(
        task_id="m_leak",
        track="math_stats",
        grader="numeric_symbolic",
        prompt="Compute the exact fraction.",
        expected={"answer": secret_math, "rel_tol": 1e-9},
        reference_solution=f"Derivation yields \\boxed{{{secret_math}}}",
    )
    math_resp = ModelResponse(
        task_id="m_leak",
        model_id="m",
        trial_index=0,
        raw_text="I got 1/2 using key sk-proj-SECRETKEY1234567890ABCDEF",
        total_latency_ms=10.0,
        usage=TokenUsage(input_tokens=5, output_tokens=5),
        estimated_usd_cost=0.001,
    )
    math_grade = GradeResult(
        task_id="m_leak",
        model_id="m",
        trial_index=0,
        track="math_stats",
        passed=False,
        score=0.0,
        grader_type="numeric_symbolic",
        reason=f"Value mismatch: got 0.5, expected {secret_math} (rel_tol=1e-09)",
        execution_ms=1.0,
    )
    prompt_out = build_repair_prompt(
        task=math_task,
        previous_response=math_resp,
        initial_grade=math_grade,
    )
    assert "numeric_mismatch" in prompt_out
    assert secret_math not in prompt_out
    assert "SECRETKEY1234567890ABCDEF" not in prompt_out

    hidden_test_token = "HIDDEN_SENTINEL_ASSERTION_VALUE_424242"
    code_task = EvalTask(
        task_id="c_leak",
        track="systems_code",
        grader="sandbox_pytest",
        prompt="Implement solve(x).",
        expected={"test_code": f"def test_hidden():\n    assert solve(1) == '{hidden_test_token}'\n"},
        reference_solution=f"def solve(x):\n    return '{hidden_test_token}'\n",
    )
    code_resp = ModelResponse(
        task_id="c_leak",
        model_id="m",
        trial_index=0,
        raw_text="def solve(x):\n    return 'wrong'\n",
        total_latency_ms=10.0,
        usage=TokenUsage(input_tokens=5, output_tokens=5),
        estimated_usd_cost=0.001,
    )
    code_grade = GradeResult(
        task_id="c_leak",
        model_id="m",
        trial_index=0,
        track="systems_code",
        passed=False,
        score=0.0,
        grader_type="sandbox_pytest",
        reason=f"Pytest failed (exit_code=1): AssertionError: assert 'wrong' == '{hidden_test_token}'",
        execution_ms=15.0,
    )
    code_prompt = build_repair_prompt(
        task=code_task,
        previous_response=code_resp,
        initial_grade=code_grade,
    )
    assert "assertion_or_test_error" in code_prompt
    assert "AssertionError" in code_prompt
    assert hidden_test_token not in code_prompt
