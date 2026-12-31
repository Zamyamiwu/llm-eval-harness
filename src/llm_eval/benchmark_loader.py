from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from llm_eval.graders.registry import get_grader
from llm_eval.interfaces import BaseProvider
from llm_eval.models import EvalTask, GradeResult, ModelResponse, TokenUsage


def compute_suite_hash(tasks: Sequence[EvalTask]) -> str:
    """Compute canonical SHA-256 hex digest invariant to key ordering and whitespace."""
    canonical_items = [
        task.model_dump(mode="json") for task in sorted(tasks, key=lambda item: item.task_id)
    ]
    canonical_bytes = json.dumps(
        canonical_items,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    ).encode("utf-8")
    return hashlib.sha256(canonical_bytes).hexdigest()


def _parse_jsonl_file(file_path: Path, seen_task_ids: set[str]) -> list[EvalTask]:
    tasks: list[EvalTask] = []
    content = file_path.read_text(encoding="utf-8")
    for line_no, raw_line in enumerate(content.splitlines(), start=1):
        stripped = raw_line.strip()
        if not stripped:
            continue
        try:
            parsed = json.loads(stripped)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Malformed JSON in {file_path}:{line_no}: {exc.msg}") from exc

        task = EvalTask.model_validate(parsed)
        if task.task_id in seen_task_ids:
            raise ValueError(f"Duplicate task_id {task.task_id!r} in {file_path}:{line_no}")
        seen_task_ids.add(task.task_id)
        tasks.append(task)
    return tasks


def load_benchmark_suite(path: Path | str) -> tuple[list[EvalTask], str]:
    """Load and validate a JSONL benchmark file (or directory of JSONL files) and compute suite_hash."""
    target = Path(path)
    if not target.exists():
        raise FileNotFoundError(f"Benchmark path does not exist: {target}")

    if target.is_dir():
        jsonl_files = sorted(p for p in target.rglob("*.jsonl") if p.is_file())
        if not jsonl_files:
            raise ValueError(f"No .jsonl benchmark files found under {target}")
    else:
        jsonl_files = [target]

    seen_ids: set[str] = set()
    all_tasks: list[EvalTask] = []
    for file_path in jsonl_files:
        file_tasks = _parse_jsonl_file(file_path, seen_ids)
        if not file_tasks:
            raise ValueError(f"Benchmark JSONL file contains zero tasks: {file_path}")
        all_tasks.extend(file_tasks)

    if not all_tasks:
        raise ValueError(f"Benchmark suite contains zero tasks: {target}")

    return all_tasks, compute_suite_hash(all_tasks)


@dataclass(frozen=True)
class SuiteValidationReport:
    files_checked: int
    total_tasks: int
    passed_tasks: int
    failures: list[str]

    @property
    def ok(self) -> bool:
        return self.files_checked > 0 and self.total_tasks > 0 and not self.failures


async def validate_benchmark_directory(
    benchmarks_dir: Path | str,
    *,
    judge_provider: BaseProvider | None = None,
) -> SuiteValidationReport:
    """Validate all JSONL benchmark files under benchmarks_dir by grading reference_solution."""
    root = Path(benchmarks_dir)
    if not root.exists() or not root.is_dir():
        return SuiteValidationReport(
            files_checked=0,
            total_tasks=0,
            passed_tasks=0,
            failures=[f"Benchmarks directory not found: {root}"],
        )

    jsonl_files = sorted(p for p in root.rglob("*.jsonl") if p.is_file())
    if not jsonl_files:
        return SuiteValidationReport(
            files_checked=0,
            total_tasks=0,
            passed_tasks=0,
            failures=[f"No .jsonl benchmark files found under {root}"],
        )

    failures: list[str] = []
    global_task_ids: dict[str, Path] = {}
    total_tasks = 0
    passed_tasks = 0

    for jsonl_path in jsonl_files:
        try:
            tasks, _suite_hash = load_benchmark_suite(jsonl_path)
        except (OSError, ValueError, TypeError) as exc:
            failures.append(f"{jsonl_path}: schema/load error: {exc}")
            continue

        for task in tasks:
            prev_path = global_task_ids.get(task.task_id)
            if prev_path is not None:
                failures.append(
                    f"{jsonl_path}: duplicate task_id {task.task_id!r} (already in {prev_path})"
                )
                total_tasks += 1
                continue
            global_task_ids[task.task_id] = jsonl_path
            total_tasks += 1

            ref_response = ModelResponse(
                task_id=task.task_id,
                model_id="reference_solution",
                trial_index=0,
                raw_text=task.reference_solution,
                total_latency_ms=0.0,
                usage=TokenUsage(input_tokens=0, output_tokens=0),
                estimated_usd_cost=0.0,
            )
            grader = get_grader(task.grader, judge_provider=judge_provider)
            grade: GradeResult = await grader.grade(task, ref_response)
            if grade.passed:
                passed_tasks += 1
            else:
                failures.append(
                    f"{jsonl_path} :: {task.task_id} ({task.grader}) failed reference grading: "
                    f"{grade.reason}"
                )

    return SuiteValidationReport(
        files_checked=len(jsonl_files),
        total_tasks=total_tasks,
        passed_tasks=passed_tasks,
        failures=failures,
    )
