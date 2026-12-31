from __future__ import annotations

import asyncio
import json
import sqlite3
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from llm_eval.interfaces import RunStoreProtocol
from llm_eval.models import (
    GradeResult,
    ModelResponse,
    RunSummary,
    TokenUsage,
    TrackType,
    TrialRecord,
)
from llm_eval.storage.sqlite_store import SQLiteRunStore


def _make_trial_pair(
    *,
    task_id: str = "task_1",
    model_id: str = "gemini-2.5-flash",
    trial_index: int = 0,
    track: TrackType = "math_stats",
    passed: bool = True,
    score: float = 1.0,
    latency_ms: float = 120.0,
    cost_usd: float = 0.001,
    raw_text: str = "42",
    reason: str = "Exact match",
    error: str | None = None,
) -> tuple[ModelResponse, GradeResult]:
    resp = ModelResponse(
        task_id=task_id,
        model_id=model_id,
        trial_index=trial_index,
        raw_text=raw_text,
        streamed=True,
        ttft_ms=min(30.0, latency_ms),
        total_latency_ms=latency_ms,
        tokens_per_sec=45.0,
        usage=TokenUsage(input_tokens=50, output_tokens=20),
        estimated_usd_cost=cost_usd,
        error=error,
    )
    grade = GradeResult(
        task_id=task_id,
        model_id=model_id,
        trial_index=trial_index,
        track=track,
        passed=passed,
        score=score,
        grader_type="numeric_symbolic",
        reason=reason,
        execution_ms=1.5,
    )
    return (resp, grade)


@pytest.mark.asyncio
async def test_wal_mode_and_pragmas_enabled(tmp_path: Path) -> None:
    db_file = tmp_path / "nested" / "runs.db"
    async with SQLiteRunStore(db_file) as store:
        protocol_ref: RunStoreProtocol = store
        assert protocol_ref is store

        pragmas = await store.get_pragmas()
        assert pragmas["journal_mode"] == "wal"
        assert pragmas["busy_timeout"] == 5000
        assert pragmas["foreign_keys"] == 1

    with sqlite3.connect(db_file) as raw_conn:
        mode = raw_conn.execute("PRAGMA journal_mode;").fetchone()
        assert mode is not None
        assert str(mode[0]).lower() == "wal"


@pytest.mark.asyncio
async def test_save_trial_before_save_run_and_roundtrip(tmp_path: Path) -> None:
    db_file = tmp_path / "roundtrip.db"
    async with SQLiteRunStore(db_file) as store:
        resp, grade = _make_trial_pair(task_id="t_alpha", trial_index=0)
        await store.save_trial("run_early", resp, grade)

        # Placeholder row should not surface as a finalized RunSummary yet
        assert await store.get_run("run_early") is None
        assert await store.list_runs() == []

        summary = RunSummary(
            run_id="run_early",
            git_commit="abc1234",
            suite_name="core_math",
            suite_hash="hash_001",
            models=["gemini-2.5-flash"],
            task_count=1,
            trials_per_task=1,
            temperature=0.0,
            metrics_by_model={"gemini-2.5-flash": {"pass_at_1": 1.0, "pass_pow_k": 1.0}},
            metrics_by_track={
                "gemini-2.5-flash": {"math_stats": {"pass_at_1": 1.0, "pass_pow_k": 1.0}}
            },
        )
        await store.save_run(summary)

        loaded_run = await store.get_run("run_early")
        assert loaded_run is not None
        assert loaded_run.run_id == "run_early"
        assert loaded_run.suite_name == "core_math"
        assert loaded_run.metrics_by_track["gemini-2.5-flash"]["math_stats"]["pass_at_1"] == 1.0

        # Upserting the run must NOT cascade-delete existing trials
        trials = await store.get_trials("run_early")
        assert len(trials) == 1
        assert trials[0].response.task_id == "t_alpha"
        assert trials[0].grade.passed is True

        pairs = await store.get_trial_pairs("run_early")
        assert len(pairs) == 1
        assert pairs[0][0].raw_text == "42"

        runs_list = await store.list_runs(limit=10)
        assert [r.run_id for r in runs_list] == ["run_early"]


@pytest.mark.asyncio
async def test_concurrent_async_and_multithreaded_save_trial_no_lock_errors(
    tmp_path: Path,
) -> None:
    db_file = tmp_path / "concurrent.db"
    async with SQLiteRunStore(db_file) as shared_store:
        # Phase 1: 60 concurrent async coroutines hitting the same store
        async_tasks = []
        for idx in range(60):
            resp, grade = _make_trial_pair(
                task_id=f"async_task_{idx // 3}",
                trial_index=idx % 3,
                passed=(idx % 2 == 0),
                score=1.0 if idx % 2 == 0 else 0.0,
            )
            async_tasks.append(shared_store.save_trial("run_concurrent", resp, grade))
        await asyncio.gather(*async_tasks)

        # Phase 2: 8 OS threads writing across distinct event loops & store instances
        def _thread_worker(worker_id: int) -> None:
            async def _inner() -> None:
                # Half the workers share `shared_store`; half open independent connections
                if worker_id % 2 == 0:
                    for j in range(10):
                        r, g = _make_trial_pair(
                            task_id=f"thread_task_{worker_id}_{j}",
                            trial_index=0,
                        )
                        await shared_store.save_trial("run_concurrent", r, g)
                else:
                    async with SQLiteRunStore(db_file) as local_store:
                        for j in range(10):
                            r, g = _make_trial_pair(
                                task_id=f"thread_task_{worker_id}_{j}",
                                trial_index=0,
                            )
                            await local_store.save_trial("run_concurrent", r, g)

            asyncio.run(_inner())

        with ThreadPoolExecutor(max_workers=8) as pool:
            futures = [pool.submit(_thread_worker, wid) for wid in range(8)]
            for fut in futures:
                fut.result()

        all_trials = await shared_store.get_trials("run_concurrent")
        assert len(all_trials) == 60 + 80


@pytest.mark.asyncio
async def test_export_jsonl_and_secret_scrubbing_and_sql_injection_safety(
    tmp_path: Path,
) -> None:
    db_file = tmp_path / "security.db"
    jsonl_path = tmp_path / "exports" / "trials.jsonl"
    tricky_task_id = "task_1'; DROP TABLE runs; --"
    secret_text = "Token sk-proj-ABCDEFGHIJKLMNOPQRSTUVWXYZ123456 leaked"

    async with SQLiteRunStore(db_file) as store:
        resp, grade = _make_trial_pair(
            task_id=tricky_task_id,
            raw_text=secret_text,
            reason="Auth header: Bearer super_secret_token_value_12345",
            error="Failed with ?api_key=MY_SECRET_QUERY_KEY",
            passed=False,
            score=0.0,
        )
        await store.save_trial("run_sec", resp, grade)
        payload = await store.export_jsonl("run_sec", jsonl_path)

        assert jsonl_path.exists()
        assert jsonl_path.read_text(encoding="utf-8") == payload
        assert "sk-proj-" not in payload
        assert "super_secret_token_value_12345" not in payload
        assert "MY_SECRET_QUERY_KEY" not in payload

        lines = payload.strip().splitlines()
        assert len(lines) == 1
        parsed = TrialRecord.model_validate_json(lines[0])
        assert parsed.response.task_id == tricky_task_id
        assert "[REDACTED_API_KEY]" in parsed.response.raw_text
        assert json.loads(lines[0])["run_id"] == "run_sec"
