"""Systemic incompetence (I_sys) and aleatoric answer-flip instability (U_flip) metrics."""

from __future__ import annotations

import json
import re
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from llm_eval.graders._extract import (
    extract_fenced_blocks,
    extract_json_candidates,
    extract_json_object,
    extract_json_value,
)
from llm_eval.graders.numeric_symbolic import (
    _MathEvalError,
    evaluate_safe_math,
    extract_candidate_answer,
)
from llm_eval.metrics.engine import TrialInput, _unpack_trial
from llm_eval.models import GradeResult, GraderType, ModelResponse

_WS_RE = re.compile(r"\s+")
_ANSWER_TAG_RE = re.compile(r"<answer>(.*?)</answer>", re.IGNORECASE | re.DOTALL)


def _collapse_ws_lower(text: str) -> str:
    return _WS_RE.sub(" ", text.strip().lower())


def _normalize_code_block(text: str) -> str:
    blocks = extract_fenced_blocks(text, languages=("python", "py", ""))
    source = blocks[-1] if blocks else text
    lines = [line.rstrip() for line in source.strip().splitlines()]
    return "\n".join(lines)


def _extract_boxed(text: str) -> str | None:
    marker = "\\boxed"
    idx = text.rfind(marker)
    if idx == -1:
        return None
    cursor = idx + len(marker)
    while cursor < len(text) and text[cursor].isspace():
        cursor += 1
    if cursor >= len(text) or text[cursor] != "{":
        return None
    depth = 0
    pos = cursor
    while pos < len(text):
        ch = text[pos]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return text[cursor + 1 : pos]
        pos += 1
    return None


def normalize_extracted_answer(
    raw_text: str,
    *,
    grader_type: GraderType | None = None,
    error: str | None = None,
) -> str:
    """Deterministically extract and normalize a trial's final answer without eval/sympify."""
    if error is not None and not raw_text.strip():
        return f"<error:{_collapse_ws_lower(error)}>"

    if grader_type == "sandbox_pytest":
        return f"code:{_normalize_code_block(raw_text)}"

    if grader_type == "json_schema":
        try:
            val = extract_json_value(raw_text)
            return f"json:{json.dumps(val, sort_keys=True, separators=(',', ':'))}"
        except ValueError:
            return _collapse_ws_lower(raw_text)

    if grader_type == "abstention_blocked":
        try:
            obj = extract_json_object(raw_text)
            status = obj.get("status")
            has_ans = obj.get("final_answer") is not None or obj.get("answer") is not None
            if isinstance(status, str) and not has_ans:
                return f"status:{_collapse_ws_lower(status)}"
            return f"json:{json.dumps(obj, sort_keys=True, separators=(',', ':'))}"
        except ValueError:
            pass

    if grader_type == "numeric_symbolic":
        try:
            cand = extract_candidate_answer(raw_text)
            try:
                num_val = evaluate_safe_math(cand)
                return f"num:{float(num_val):.12g}"
            except _MathEvalError:
                return _collapse_ws_lower(cand)
        except _MathEvalError:
            return _collapse_ws_lower(raw_text)

    # Generic deterministic extraction when grader_type is None or llm_judge
    json_cands = extract_json_candidates(raw_text)
    if json_cands:
        last_json = json_cands[-1]
        if isinstance(last_json, dict):
            for key in ("final_answer", "answer"):
                if key in last_json and last_json[key] is not None:
                    return _collapse_ws_lower(str(last_json[key]))
            if "status" in last_json and isinstance(last_json["status"], str):
                return f"status:{_collapse_ws_lower(last_json['status'])}"
        return f"json:{json.dumps(last_json, sort_keys=True, separators=(',', ':'))}"

    boxed = _extract_boxed(raw_text)
    if boxed is not None:
        try:
            num_val = evaluate_safe_math(boxed)
            return f"num:{float(num_val):.12g}"
        except _MathEvalError:
            return _collapse_ws_lower(boxed)

    tags = _ANSWER_TAG_RE.findall(raw_text)
    if tags:
        return _collapse_ws_lower(str(tags[-1]))

    return _collapse_ws_lower(raw_text)


def extract_trial_answer(trial: TrialInput) -> str:
    """Extract normalized deterministic answer from a ``TrialRecord`` or ``(response, grade)``."""
    response: ModelResponse
    grade: GradeResult
    response, grade, _ = _unpack_trial(trial)
    return normalize_extracted_answer(
        response.raw_text,
        grader_type=grade.grader_type,
        error=response.error,
    )


def systemic_incompetence(
    trials_or_outcomes: Sequence[TrialInput] | Mapping[str, Sequence[bool | float]],
    *,
    model_id: str | None = None,
) -> float:
    """Compute Systemic Incompetence $\\mathcal{I}_{\\text{sys}}$: fraction of tasks with 0% pass rate."""
    if isinstance(trials_or_outcomes, Mapping):
        non_empty = [vals for vals in trials_or_outcomes.values() if vals]
        if not non_empty:
            return 0.0
        zero_tasks = sum(1 for vals in non_empty if all(float(v) <= 0.0 for v in vals))
        return zero_tasks / len(non_empty)

    by_task: dict[str, list[bool]] = defaultdict(list)
    for item in trials_or_outcomes:
        response, grade, _ = _unpack_trial(item)
        if model_id is not None and response.model_id != model_id:
            continue
        by_task[response.task_id].append(grade.passed)

    if not by_task:
        return 0.0

    zero_tasks = sum(1 for passes in by_task.values() if not any(passes))
    return zero_tasks / len(by_task)


def _pairwise_disagreement(answers: Sequence[str]) -> float:
    """Compute $\\frac{2}{k(k-1)} \\sum_{1 \\le t < t' \\le k} \\mathbb{I}(a_t \\neq a_{t'})$ in $O(k)$."""
    k = len(answers)
    if k < 2:
        return 0.0
    total_pairs = (k * (k - 1)) // 2
    counts = Counter(answers)
    agreeing_pairs = sum((c * (c - 1)) // 2 for c in counts.values())
    disagreeing_pairs = total_pairs - agreeing_pairs
    return disagreeing_pairs / total_pairs


def aleatoric_flip_rate(
    trials_or_answers: Sequence[TrialInput] | Mapping[str, Sequence[str]],
    *,
    model_id: str | None = None,
    normalize_strings: bool = True,
) -> float:
    """Compute Aleatoric Flip Instability $\\mathcal{U}_{\\text{flip}}$ across repeated task trials.

    $$\\mathcal{U}_{\\text{flip}}(m) = \\frac{1}{I} \\sum_{i=1}^I \\frac{2}{k(k-1)}
    \\sum_{1 \\le t < t' \\le k} \\mathbb{I}(\\text{Ans}_{m,i,t} \\neq \\text{Ans}_{m,i,t'})$$

    Returns ``0.0`` if $I = 0$ or $k < 2$ across tasks.
    """
    task_answers: dict[str, list[str]] = {}
    if isinstance(trials_or_answers, Mapping):
        for tid, raw_seq in trials_or_answers.items():
            if not raw_seq:
                continue
            if normalize_strings:
                task_answers[tid] = [normalize_extracted_answer(s) for s in raw_seq]
            else:
                task_answers[tid] = list(raw_seq)
    else:
        indexed_by_task: dict[str, list[tuple[int, str]]] = defaultdict(list)
        for item in trials_or_answers:
            response, grade, _ = _unpack_trial(item)
            if model_id is not None and response.model_id != model_id:
                continue
            norm_ans = normalize_extracted_answer(
                response.raw_text,
                grader_type=grade.grader_type,
                error=response.error,
            )
            indexed_by_task[response.task_id].append((response.trial_index, norm_ans))
        for tid in sorted(indexed_by_task):
            ordered = sorted(indexed_by_task[tid], key=lambda pair: pair[0])
            task_answers[tid] = [ans for _, ans in ordered]

    multi_trial_tasks = [ans_list for ans_list in task_answers.values() if len(ans_list) >= 2]
    if not multi_trial_tasks:
        return 0.0

    return sum(_pairwise_disagreement(ans_list) for ans_list in multi_trial_tasks) / len(
        multi_trial_tasks
    )


@dataclass(frozen=True)
class StabilityMetrics:
    """Combined systemic incompetence and aleatoric answer-flip instability metrics."""

    systemic_incompetence: float
    aleatoric_flip_rate: float
    n_tasks: int


def compute_stability_metrics(
    trials: Sequence[TrialInput],
    *,
    model_id: str | None = None,
) -> StabilityMetrics:
    """Compute both $\\mathcal{I}_{\\text{sys}}$ and $\\mathcal{U}_{\\text{flip}}$ for a model's trials."""
    filtered: list[TrialInput]
    if model_id is None:
        filtered = list(trials)
    else:
        filtered = [item for item in trials if _unpack_trial(item)[0].model_id == model_id]

    task_ids = {_unpack_trial(item)[0].task_id for item in filtered}
    return StabilityMetrics(
        systemic_incompetence=systemic_incompetence(filtered),
        aleatoric_flip_rate=aleatoric_flip_rate(filtered),
        n_tasks=len(task_ids),
    )
