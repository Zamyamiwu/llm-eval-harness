from __future__ import annotations

import math
import time

from llm_eval.graders._extract import extract_json_object
from llm_eval.interfaces import BaseGrader, BaseProvider
from llm_eval.models import EvalTask, GradeResult, GraderType, ModelResponse


class LlmJudgeGrader(BaseGrader):
    """Rubric-based grader delegating structured judgment to an injected BaseProvider."""

    def __init__(self, provider: BaseProvider | None = None) -> None:
        self._provider = provider

    @property
    def grader_type(self) -> GraderType:
        return "llm_judge"

    async def grade(self, task: EvalTask, response: ModelResponse) -> GradeResult:
        start = time.perf_counter()

        if response.error is not None:
            elapsed_ms = max(0.0, (time.perf_counter() - start) * 1000.0)
            return GradeResult(
                task_id=task.task_id,
                model_id=response.model_id,
                trial_index=response.trial_index,
                track=task.track,
                passed=False,
                score=0.0,
                grader_type=self.grader_type,
                reason=f"Model response error: {response.error}",
                execution_ms=elapsed_ms,
            )

        if self._provider is None:
            elapsed_ms = max(0.0, (time.perf_counter() - start) * 1000.0)
            return GradeResult(
                task_id=task.task_id,
                model_id=response.model_id,
                trial_index=response.trial_index,
                track=task.track,
                passed=False,
                score=0.0,
                grader_type=self.grader_type,
                reason="LlmJudgeGrader requires an injected BaseProvider instance",
                execution_ms=elapsed_ms,
            )

        rubric = str(task.expected.get("rubric", "Evaluate accuracy and completeness."))
        judge_prompt = (
            "You are a strict evaluation judge. Return ONLY JSON with keys "
            '{"passed": bool, "score": float, "reason": str} where score is in [0.0, 1.0].\n\n'
            f"Task Prompt:\n{task.prompt}\n\n"
            f"Reference Solution:\n{task.reference_solution}\n\n"
            f"Rubric:\n{rubric}\n\n"
            f"Candidate Response:\n{response.raw_text}\n"
        )

        judge_resp = await self._provider.generate(
            judge_prompt,
            task_id=f"judge:{task.task_id}",
            trial_index=response.trial_index,
            temperature=0.0,
            timeout_sec=task.timeout_sec,
            stream=False,
        )

        if judge_resp.error is not None:
            elapsed_ms = max(0.0, (time.perf_counter() - start) * 1000.0)
            return GradeResult(
                task_id=task.task_id,
                model_id=response.model_id,
                trial_index=response.trial_index,
                track=task.track,
                passed=False,
                score=0.0,
                grader_type=self.grader_type,
                reason=f"Judge provider error: {judge_resp.error}",
                execution_ms=elapsed_ms,
            )

        try:
            verdict = extract_json_object(judge_resp.raw_text)
            raw_passed = verdict.get("passed")
            raw_score = verdict.get("score")
            raw_reason = str(verdict.get("reason", "Judged by LLM"))
            if not isinstance(raw_passed, bool):
                raise TypeError("Judge JSON 'passed' must be a boolean")
            if isinstance(raw_score, bool) or not isinstance(raw_score, (int, float)):
                raise TypeError("Judge JSON 'score' must be numeric")
            score = float(raw_score)
            if not math.isfinite(score) or score < 0.0 or score > 1.0:
                raise ValueError("Judge JSON 'score' must be within [0.0, 1.0]")
            passed = raw_passed
            reason = raw_reason
        except (ValueError, TypeError) as exc:
            passed = False
            score = 0.0
            reason = f"Malformed judge output: {exc}"

        elapsed_ms = max(0.0, (time.perf_counter() - start) * 1000.0)
        return GradeResult(
            task_id=task.task_id,
            model_id=response.model_id,
            trial_index=response.trial_index,
            track=task.track,
            passed=passed,
            score=score,
            grader_type=self.grader_type,
            reason=reason,
            execution_ms=elapsed_ms,
        )
