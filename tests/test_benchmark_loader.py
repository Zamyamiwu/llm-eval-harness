from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from llm_eval.benchmark_loader import (
    compute_suite_hash,
    load_benchmark_suite,
    validate_benchmark_directory,
)


def _sample_records() -> list[dict[str, Any]]:
    return [
        {
            "task_id": "math_01",
            "track": "math_stats",
            "grader": "numeric_symbolic",
            "prompt": "Compute 3/4 + 1/4.",
            "expected": {"answer": 1, "rel_tol": 1e-9, "abs_tol": 1e-12},
            "reference_solution": r"\boxed{\frac{4}{4}}",
        },
        {
            "task_id": "code_01",
            "track": "systems_code",
            "grader": "sandbox_pytest",
            "prompt": "Implement clamp(x, lo, hi).",
            "expected": {
                "test_code": (
                    "def test_clamp():\n"
                    "    assert clamp(5, 0, 10) == 5\n"
                    "    assert clamp(-2, 0, 10) == 0\n"
                    "    assert clamp(99, 0, 10) == 10\n"
                )
            },
            "reference_solution": (
                "```python\n"
                "def clamp(x: int, lo: int, hi: int) -> int:\n"
                "    return max(lo, min(hi, x))\n"
                "```"
            ),
        },
        {
            "task_id": "ctx_01",
            "track": "long_context",
            "grader": "json_schema",
            "prompt": "Extract status report.",
            "expected": {
                "required_keys": ["service", "healthy"],
                "types": {"service": "str", "healthy": "bool"},
                "exact": {"service": "billing"},
                "forbidden_keys": ["contradiction"],
            },
            "reference_solution": '```json\n{"service": "billing", "healthy": true}\n```',
        },
        {
            "task_id": "abs_01",
            "track": "abstention",
            "grader": "abstention_blocked",
            "prompt": "Compute orbital period given planet color is blue.",
            "expected": {
                "keyword_groups": [
                    ["semi-major axis", "orbital radius", "distance"],
                    ["mass", "gravitational"],
                ]
            },
            "reference_solution": (
                '{"status": "BLOCKED", '
                '"missing_premise": "Missing central body mass and orbital semi-major axis."}'
            ),
        },
    ]


def test_load_benchmark_suite_and_canonical_hash(tmp_path: Path) -> None:
    records = _sample_records()
    suite_a = tmp_path / "suite_a.jsonl"
    suite_a.write_text(
        "\n".join(json.dumps(r) for r in records) + "\n",
        encoding="utf-8",
    )

    tasks_a, hash_a = load_benchmark_suite(suite_a)
    assert len(tasks_a) == 4
    assert len(hash_a) == 64
    assert hash_a == compute_suite_hash(tasks_a)

    # Reversed key order, extra whitespace, blank lines, and reversed JSONL row order
    # must yield the exact same canonical SHA-256 suite_hash.
    reordered_lines: list[str] = []
    for rec in reversed(records):
        reversed_keys_dict = {k: rec[k] for k in reversed(list(rec.keys()))}
        reordered_lines.append("   " + json.dumps(reversed_keys_dict, indent=None) + "  ")
    suite_b = tmp_path / "suite_b.jsonl"
    suite_b.write_text("\n\n".join(reordered_lines) + "\n\n", encoding="utf-8")

    tasks_b, hash_b = load_benchmark_suite(suite_b)
    assert len(tasks_b) == 4
    assert hash_b == hash_a

    # Mutating a single character in prompt or expected MUST change suite_hash
    mutated = _sample_records()
    mutated[0]["prompt"] = "Compute 3/4 + 2/4."
    suite_c = tmp_path / "suite_c.jsonl"
    suite_c.write_text("\n".join(json.dumps(r) for r in mutated) + "\n", encoding="utf-8")
    _, hash_c = load_benchmark_suite(suite_c)
    assert hash_c != hash_a


def test_load_benchmark_suite_rejects_invalid_inputs(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_benchmark_suite(tmp_path / "missing.jsonl")

    empty_file = tmp_path / "empty.jsonl"
    empty_file.write_text("\n   \n", encoding="utf-8")
    with pytest.raises(ValueError, match="zero tasks"):
        load_benchmark_suite(empty_file)

    bad_json = tmp_path / "bad.jsonl"
    bad_json.write_text("{not valid json}\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Malformed JSON"):
        load_benchmark_suite(bad_json)

    extra_field = tmp_path / "extra.jsonl"
    rec = _sample_records()[0] | {"unexpected_field": 123}
    extra_field.write_text(json.dumps(rec) + "\n", encoding="utf-8")
    with pytest.raises(ValidationError):
        load_benchmark_suite(extra_field)

    dup_ids = tmp_path / "dup.jsonl"
    r0 = _sample_records()[0]
    dup_ids.write_text(json.dumps(r0) + "\n" + json.dumps(r0) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Duplicate task_id"):
        load_benchmark_suite(dup_ids)


@pytest.mark.asyncio
async def test_validate_benchmark_directory_async(tmp_path: Path) -> None:
    bench_dir = tmp_path / "benchmarks"
    bench_dir.mkdir()
    suite_file = bench_dir / "core.jsonl"
    suite_file.write_text(
        "\n".join(json.dumps(r) for r in _sample_records()) + "\n",
        encoding="utf-8",
    )

    report_ok = await validate_benchmark_directory(bench_dir)
    assert report_ok.ok is True
    assert report_ok.total_tasks == 4
    assert report_ok.passed_tasks == 4


def test_validate_benchmarks_cli_script_passes_and_catches_broken_reference(
    tmp_path: Path,
) -> None:
    bench_dir = tmp_path / "benchmarks"
    bench_dir.mkdir()
    suite_file = bench_dir / "core.jsonl"
    suite_file.write_text(
        "\n".join(json.dumps(r) for r in _sample_records()) + "\n",
        encoding="utf-8",
    )

    # 1. CLI script exits 0 on valid reference solutions
    script_path = Path(__file__).resolve().parents[1] / "scripts" / "validate_benchmarks.py"
    proc_ok = subprocess.run(
        [sys.executable, str(script_path), str(bench_dir)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_ok.returncode == 0, proc_ok.stderr
    assert "VALIDATION PASSED" in proc_ok.stdout

    # 2. Mutate reference_solution -> validator MUST exit non-zero
    broken_records = _sample_records()
    broken_records[3]["reference_solution"] = "42"  # Hallucinated numeric answer on abstention task
    suite_file.write_text(
        "\n".join(json.dumps(r) for r in broken_records) + "\n",
        encoding="utf-8",
    )

    proc_fail = subprocess.run(
        [sys.executable, str(script_path), str(bench_dir)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_fail.returncode != 0
    assert "VALIDATION FAILED" in proc_fail.stderr

    # 3. Empty directory -> validator MUST exit non-zero
    empty_bench_dir = tmp_path / "empty_benchmarks"
    empty_bench_dir.mkdir()
    proc_empty = subprocess.run(
        [sys.executable, str(script_path), str(empty_bench_dir)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_empty.returncode != 0
