#!/usr/bin/env python3
from __future__ import annotations

import argparse
import asyncio
import sys
from collections.abc import Sequence
from pathlib import Path

from llm_eval.benchmark_loader import validate_benchmark_directory


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Validate all benchmark JSONL suites and verify reference solutions pass graders."
    )
    parser.add_argument(
        "benchmarks_dir",
        nargs="?",
        default="benchmarks",
        help="Directory containing benchmark .jsonl suites (default: benchmarks)",
    )
    return parser


async def _run_async(benchmarks_dir: Path) -> int:
    report = await validate_benchmark_directory(benchmarks_dir)
    if not report.ok:
        for failure in report.failures:
            print(f"[FAIL] {failure}", file=sys.stderr)
        print(
            f"VALIDATION FAILED: {report.passed_tasks}/{report.total_tasks} tasks passed "
            f"across {report.files_checked} file(s).",
            file=sys.stderr,
        )
        return 1

    print(
        f"VALIDATION PASSED: {report.passed_tasks}/{report.total_tasks} tasks passed "
        f"across {report.files_checked} file(s)."
    )
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    return asyncio.run(_run_async(Path(args.benchmarks_dir)))


if __name__ == "__main__":
    raise SystemExit(main())
