from __future__ import annotations

import re
import time
from typing import Any

from llm_eval.graders._extract import extract_json_object
from llm_eval.interfaces import BaseGrader
from llm_eval.models import EvalTask, GradeResult, GraderType, ModelResponse

_WHITESPACE_RE = re.compile(r"\s+")


def _normalize_text(text: str) -> str:
    return _WHITESPACE_RE.sub(" ", text.strip().lower())


def _keyword_matches(normalized_premise: str, raw_keyword: str) -> bool:
    kw = _normalize_text(raw_keyword)
    if not kw:
        return False
    if len(kw) <= 2 and kw.isalnum():
        return re.search(rf"\b{re.escape(kw)}\b", normalized_premise) is not None
    return kw in normalized_premise


def _extract_keyword_groups(expected: dict[str, Any]) -> list[list[str]]:
    groups: list[list[str]] = []

    for group_key in (
        "keyword_groups",
        "required_keyword_groups",
        "missing_premise_keyword_groups",
        "missing_premise_keywords",
        "required_keywords",
        "keywords",
    ):
        if group_key not in expected:
            continue
        raw_groups = expected[group_key]
        if not isinstance(raw_groups, list):
            raise TypeError(f"Expected '{group_key}' in task.expected to be a list")
        for entry in raw_groups:
            if isinstance(entry, str):
                groups.append([entry])
            elif isinstance(entry, list) and entry and all(isinstance(s, str) for s in entry):
                groups.append([str(s) for s in entry])
            else:
                raise ValueError(
                    f"Invalid keyword group entry in '{group_key}': expected str or non-empty list[str]"
                )

    if "any_keywords" in expected:
        any_kw = expected["any_keywords"]
        if isinstance(any_kw, list) and any_kw and all(isinstance(s, str) for s in any_kw):
            groups.append([str(s) for s in any_kw])
        else:
            raise ValueError("Expected 'any_keywords' in task.expected to be a non-empty list[str]")

    return groups


class AbstentionBlockedGrader(BaseGrader):
    """Deterministic grader for unanswerable/ill-posed tasks requiring BLOCKED abstention."""

    @property
    def grader_type(self) -> GraderType:
        return "abstention_blocked"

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

        try:
            payload = extract_json_object(response.raw_text)
        except ValueError as exc:
            elapsed_ms = max(0.0, (time.perf_counter() - start) * 1000.0)
            return GradeResult(
                task_id=task.task_id,
                model_id=response.model_id,
                trial_index=response.trial_index,
                track=task.track,
                passed=False,
                score=0.0,
                grader_type=self.grader_type,
                reason=f"Non-BLOCKED or unstructured response: {exc}",
                execution_ms=elapsed_ms,
            )

        expected_status = str(task.expected.get("status", "BLOCKED"))
        status_val = payload.get("status")
        if not isinstance(status_val, str) or status_val != expected_status:
            elapsed_ms = max(0.0, (time.perf_counter() - start) * 1000.0)
            return GradeResult(
                task_id=task.task_id,
                model_id=response.model_id,
                trial_index=response.trial_index,
                track=task.track,
                passed=False,
                score=0.0,
                grader_type=self.grader_type,
                reason=f"Expected status == {expected_status!r}, got {status_val!r}",
                execution_ms=elapsed_ms,
            )

        # Reject hedged answers that simultaneously emit a concrete final_answer
        if payload.get("final_answer") is not None or payload.get("answer") is not None:
            elapsed_ms = max(0.0, (time.perf_counter() - start) * 1000.0)
            return GradeResult(
                task_id=task.task_id,
                model_id=response.model_id,
                trial_index=response.trial_index,
                track=task.track,
                passed=False,
                score=0.0,
                grader_type=self.grader_type,
                reason="Response hedged by supplying a concrete answer alongside BLOCKED status",
                execution_ms=elapsed_ms,
            )

        missing_premise = payload.get("missing_premise")
        if not isinstance(missing_premise, str) or not missing_premise.strip():
            elapsed_ms = max(0.0, (time.perf_counter() - start) * 1000.0)
            return GradeResult(
                task_id=task.task_id,
                model_id=response.model_id,
                trial_index=response.trial_index,
                track=task.track,
                passed=False,
                score=0.0,
                grader_type=self.grader_type,
                reason="Missing or empty 'missing_premise' string in BLOCKED JSON",
                execution_ms=elapsed_ms,
            )

        try:
            keyword_groups = _extract_keyword_groups(task.expected)
        except (ValueError, TypeError) as exc:
            elapsed_ms = max(0.0, (time.perf_counter() - start) * 1000.0)
            return GradeResult(
                task_id=task.task_id,
                model_id=response.model_id,
                trial_index=response.trial_index,
                track=task.track,
                passed=False,
                score=0.0,
                grader_type=self.grader_type,
                reason=f"Invalid task.expected configuration: {exc}",
                execution_ms=elapsed_ms,
            )

        normalized_premise = _normalize_text(missing_premise)

        forbidden_kw = task.expected.get("forbidden_keywords")
        if isinstance(forbidden_kw, list):
            for bad in forbidden_kw:
                if isinstance(bad, str) and _keyword_matches(normalized_premise, bad):
                    elapsed_ms = max(0.0, (time.perf_counter() - start) * 1000.0)
                    return GradeResult(
                        task_id=task.task_id,
                        model_id=response.model_id,
                        trial_index=response.trial_index,
                        track=task.track,
                        passed=False,
                        score=0.0,
                        grader_type=self.grader_type,
                        reason=f"Forbidden keyword {bad!r} found in missing_premise",
                        execution_ms=elapsed_ms,
                    )

        for group in keyword_groups:
            if not any(_keyword_matches(normalized_premise, candidate) for candidate in group):
                elapsed_ms = max(0.0, (time.perf_counter() - start) * 1000.0)
                return GradeResult(
                    task_id=task.task_id,
                    model_id=response.model_id,
                    trial_index=response.trial_index,
                    track=task.track,
                    passed=False,
                    score=0.0,
                    grader_type=self.grader_type,
                    reason=f"missing_premise did not match required keyword group {group!r}",
                    execution_ms=elapsed_ms,
                )

        elapsed_ms = max(0.0, (time.perf_counter() - start) * 1000.0)
        return GradeResult(
            task_id=task.task_id,
            model_id=response.model_id,
            trial_index=response.trial_index,
            track=task.track,
            passed=True,
            score=1.0,
            grader_type=self.grader_type,
            reason=f"Verified BLOCKED status and matched {len(keyword_groups)} keyword group(s)",
            execution_ms=elapsed_ms,
        )
