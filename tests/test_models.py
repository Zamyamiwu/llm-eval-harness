from __future__ import annotations

import pytest
from pydantic import ValidationError

from llm_eval.interfaces import BaseGrader, BaseProvider, RunStoreProtocol
from llm_eval.models import (
    EvalTask,
    GradeResult,
    ModelResponse,
    RunSummary,
    TokenUsage,
)


def test_token_usage_valid() -> None:
    usage = TokenUsage(
        input_tokens=10,
        output_tokens=20,
        reasoning_tokens=5,
        reasoning_included_in_output=True,
    )
    assert usage.input_tokens == 10
    assert usage.output_tokens == 20
    assert usage.reasoning_tokens == 5
    assert usage.reasoning_included_in_output is True


def test_token_usage_negative_tokens_rejected() -> None:
    with pytest.raises(ValidationError):
        TokenUsage(input_tokens=-1, output_tokens=10)

    with pytest.raises(ValidationError):
        TokenUsage(input_tokens=10, output_tokens=-1)

    with pytest.raises(ValidationError):
        TokenUsage(input_tokens=10, output_tokens=10, reasoning_tokens=-1)


def test_token_usage_extra_forbidden() -> None:
    with pytest.raises(ValidationError):
        TokenUsage.model_validate({"input_tokens": 10, "output_tokens": 10, "extra_field": 123})


def test_eval_task_validation() -> None:
    task = EvalTask(
        task_id="task_1",
        track="math_stats",
        grader="numeric_symbolic",
        prompt="Solve 1+1",
        expected={"answer": 2},
        reference_solution="2",
    )
    assert task.task_id == "task_1"
    assert task.timeout_sec == 30.0

    # Test invalid track
    with pytest.raises(ValidationError):
        EvalTask(
            task_id="task_1",
            track="invalid_track",  # type: ignore[arg-type]
            grader="numeric_symbolic",
            prompt="Solve 1+1",
            expected={},
            reference_solution="2",
        )

    # Test invalid timeout
    with pytest.raises(ValidationError):
        EvalTask(
            task_id="task_1",
            track="math_stats",
            grader="numeric_symbolic",
            prompt="Solve 1+1",
            expected={},
            reference_solution="2",
            timeout_sec=0.0,
        )

    # Test extra field forbidden
    with pytest.raises(ValidationError):
        EvalTask.model_validate(
            {
                "task_id": "task_1",
                "track": "math_stats",
                "grader": "numeric_symbolic",
                "prompt": "Solve 1+1",
                "expected": {},
                "reference_solution": "2",
                "extra": "bad",
            }
        )


def test_model_response_validation() -> None:
    usage = TokenUsage(input_tokens=5, output_tokens=15)
    resp = ModelResponse(
        task_id="task_1",
        model_id="gemini-2.5-flash",
        trial_index=0,
        raw_text="Answer: 2",
        total_latency_ms=120.5,
        usage=usage,
        estimated_usd_cost=0.0001,
    )
    assert resp.raw_text == "Answer: 2"
    assert resp.trial_index == 0
    assert resp.timestamp_utc.tzinfo is not None

    # Test negative trial_index
    with pytest.raises(ValidationError):
        ModelResponse(
            task_id="task_1",
            model_id="m",
            trial_index=-1,
            raw_text="test",
            total_latency_ms=10.0,
            usage=usage,
            estimated_usd_cost=0.0,
        )

    # Test negative latency
    with pytest.raises(ValidationError):
        ModelResponse(
            task_id="task_1",
            model_id="m",
            trial_index=0,
            raw_text="test",
            total_latency_ms=-1.0,
            usage=usage,
            estimated_usd_cost=0.0,
        )

    # Test negative cost
    with pytest.raises(ValidationError):
        ModelResponse(
            task_id="task_1",
            model_id="m",
            trial_index=0,
            raw_text="test",
            total_latency_ms=10.0,
            usage=usage,
            estimated_usd_cost=-0.01,
        )

    # Test extra field forbidden
    with pytest.raises(ValidationError):
        ModelResponse.model_validate(
            {
                "task_id": "task_1",
                "model_id": "m",
                "trial_index": 0,
                "raw_text": "test",
                "total_latency_ms": 10.0,
                "usage": usage.model_dump(),
                "estimated_usd_cost": 0.0,
                "unknown_field": True,
            }
        )


def test_grade_result_score_bounds() -> None:
    res = GradeResult(
        task_id="t1",
        model_id="m1",
        trial_index=0,
        passed=True,
        score=1.0,
        grader_type="numeric_symbolic",
        reason="Matched exact value",
        execution_ms=2.5,
    )
    assert res.score == 1.0

    # Score < 0.0
    with pytest.raises(ValidationError):
        GradeResult(
            task_id="t1",
            model_id="m1",
            trial_index=0,
            passed=False,
            score=-0.1,
            grader_type="numeric_symbolic",
            reason="fail",
            execution_ms=1.0,
        )

    # Score > 1.0
    with pytest.raises(ValidationError):
        GradeResult(
            task_id="t1",
            model_id="m1",
            trial_index=0,
            passed=True,
            score=1.01,
            grader_type="numeric_symbolic",
            reason="pass",
            execution_ms=1.0,
        )

    # Extra field forbidden
    with pytest.raises(ValidationError):
        GradeResult.model_validate(
            {
                "task_id": "t1",
                "model_id": "m1",
                "trial_index": 0,
                "passed": True,
                "score": 0.5,
                "grader_type": "numeric_symbolic",
                "reason": "half",
                "execution_ms": 1.0,
                "extra": 123,
            }
        )


def test_run_summary_validation() -> None:
    summary = RunSummary(
        run_id="run_123",
        git_commit="abcdef1",
        suite_hash="hash987",
        models=["model_a"],
        trials_per_task=3,
        metrics_by_model={"model_a": {"accuracy": 0.95}},
    )
    assert summary.trials_per_task == 3
    assert summary.created_at_utc.tzinfo is not None

    with pytest.raises(ValidationError):
        RunSummary(
            run_id="run_123",
            git_commit="abcdef1",
            suite_hash="hash987",
            models=["model_a"],
            trials_per_task=0,
            metrics_by_model={},
        )

    with pytest.raises(ValidationError):
        RunSummary.model_validate(
            {
                "run_id": "run_123",
                "git_commit": "abcdef1",
                "suite_hash": "hash987",
                "models": ["model_a"],
                "trials_per_task": 1,
                "metrics_by_model": {},
                "extra_key": "bad",
            }
        )


def test_interfaces_and_protocols() -> None:
    assert issubclass(BaseProvider, object)
    assert issubclass(BaseGrader, object)

    class DummyStore:
        def init_db(self) -> None:
            pass

        def save_run(self, summary: RunSummary) -> None:
            pass

        def save_trial(self, run_id: str, response: ModelResponse, grade: GradeResult) -> None:
            pass

        def get_run(self, run_id: str) -> RunSummary | None:
            return None

    store: RunStoreProtocol = DummyStore()
    assert store is not None
