"""SQLite-backed storage engine implementing RunStoreProtocol."""

from __future__ import annotations

import asyncio
import json
import sqlite3
import threading
from datetime import UTC, datetime
from pathlib import Path
from types import TracebackType
from typing import Any, Self, cast
from weakref import WeakKeyDictionary

from llm_eval.interfaces import RunStoreProtocol
from llm_eval.models import (
    GradeResult,
    GraderType,
    ModelResponse,
    RunSummary,
    TokenUsage,
    TrackType,
    TrialRecord,
    redact_secrets,
)

_PRAGMA_STATEMENTS: tuple[str, ...] = (
    "PRAGMA journal_mode=WAL;",
    "PRAGMA busy_timeout=5000;",
    "PRAGMA foreign_keys=ON;",
)

_CREATE_RUNS_TABLE_SQL = """
CREATE TABLE IF NOT EXISTS runs (
    run_id TEXT PRIMARY KEY,
    git_commit TEXT NOT NULL,
    suite_name TEXT NOT NULL,
    suite_hash TEXT NOT NULL,
    created_at_utc TEXT NOT NULL,
    models_json TEXT NOT NULL,
    task_count INTEGER NOT NULL,
    trials_per_task INTEGER NOT NULL,
    temperature REAL NOT NULL,
    metrics_by_model_json TEXT NOT NULL,
    metrics_by_track_json TEXT NOT NULL,
    is_placeholder INTEGER NOT NULL DEFAULT 0
);
"""

_CREATE_TRIALS_TABLE_SQL = """
CREATE TABLE IF NOT EXISTS trials (
    run_id TEXT NOT NULL,
    task_id TEXT NOT NULL,
    model_id TEXT NOT NULL,
    trial_index INTEGER NOT NULL,
    track TEXT,
    raw_text TEXT NOT NULL,
    streamed INTEGER NOT NULL,
    ttft_ms REAL,
    total_latency_ms REAL NOT NULL,
    tokens_per_sec REAL,
    usage_json TEXT NOT NULL,
    estimated_usd_cost REAL NOT NULL,
    error TEXT,
    timestamp_utc TEXT NOT NULL,
    passed INTEGER NOT NULL,
    score REAL NOT NULL,
    grader_type TEXT NOT NULL,
    reason TEXT NOT NULL,
    execution_ms REAL NOT NULL,
    PRIMARY KEY (run_id, task_id, model_id, trial_index),
    FOREIGN KEY (run_id) REFERENCES runs(run_id) ON DELETE CASCADE
);
"""

_CREATE_TRIALS_INDEX_SQL = """
CREATE INDEX IF NOT EXISTS idx_trials_run_id ON trials(run_id);
"""

_UPSERT_RUN_SQL = """
INSERT INTO runs (
    run_id,
    git_commit,
    suite_name,
    suite_hash,
    created_at_utc,
    models_json,
    task_count,
    trials_per_task,
    temperature,
    metrics_by_model_json,
    metrics_by_track_json,
    is_placeholder
) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 0)
ON CONFLICT(run_id) DO UPDATE SET
    git_commit = excluded.git_commit,
    suite_name = excluded.suite_name,
    suite_hash = excluded.suite_hash,
    created_at_utc = excluded.created_at_utc,
    models_json = excluded.models_json,
    task_count = excluded.task_count,
    trials_per_task = excluded.trials_per_task,
    temperature = excluded.temperature,
    metrics_by_model_json = excluded.metrics_by_model_json,
    metrics_by_track_json = excluded.metrics_by_track_json,
    is_placeholder = 0;
"""

_INSERT_PLACEHOLDER_RUN_SQL = """
INSERT OR IGNORE INTO runs (
    run_id,
    git_commit,
    suite_name,
    suite_hash,
    created_at_utc,
    models_json,
    task_count,
    trials_per_task,
    temperature,
    metrics_by_model_json,
    metrics_by_track_json,
    is_placeholder
) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 1);
"""

_UPSERT_TRIAL_SQL = """
INSERT INTO trials (
    run_id,
    task_id,
    model_id,
    trial_index,
    track,
    raw_text,
    streamed,
    ttft_ms,
    total_latency_ms,
    tokens_per_sec,
    usage_json,
    estimated_usd_cost,
    error,
    timestamp_utc,
    passed,
    score,
    grader_type,
    reason,
    execution_ms
) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
ON CONFLICT(run_id, task_id, model_id, trial_index) DO UPDATE SET
    track = excluded.track,
    raw_text = excluded.raw_text,
    streamed = excluded.streamed,
    ttft_ms = excluded.ttft_ms,
    total_latency_ms = excluded.total_latency_ms,
    tokens_per_sec = excluded.tokens_per_sec,
    usage_json = excluded.usage_json,
    estimated_usd_cost = excluded.estimated_usd_cost,
    error = excluded.error,
    timestamp_utc = excluded.timestamp_utc,
    passed = excluded.passed,
    score = excluded.score,
    grader_type = excluded.grader_type,
    reason = excluded.reason,
    execution_ms = excluded.execution_ms;
"""

_SELECT_RUN_SQL = """
SELECT
    run_id,
    git_commit,
    suite_name,
    suite_hash,
    created_at_utc,
    models_json,
    task_count,
    trials_per_task,
    temperature,
    metrics_by_model_json,
    metrics_by_track_json
FROM runs
WHERE run_id = ? AND is_placeholder = 0;
"""

_LIST_RUNS_SQL = """
SELECT
    run_id,
    git_commit,
    suite_name,
    suite_hash,
    created_at_utc,
    models_json,
    task_count,
    trials_per_task,
    temperature,
    metrics_by_model_json,
    metrics_by_track_json
FROM runs
WHERE is_placeholder = 0
ORDER BY created_at_utc DESC, rowid DESC
LIMIT ?;
"""

_SELECT_TRIALS_SQL = """
SELECT
    run_id,
    task_id,
    model_id,
    trial_index,
    track,
    raw_text,
    streamed,
    ttft_ms,
    total_latency_ms,
    tokens_per_sec,
    usage_json,
    estimated_usd_cost,
    error,
    timestamp_utc,
    passed,
    score,
    grader_type,
    reason,
    execution_ms
FROM trials
WHERE run_id = ?
ORDER BY task_id ASC, model_id ASC, trial_index ASC;
"""


def _parse_utc_datetime(raw: str) -> datetime:
    parsed = datetime.fromisoformat(raw)
    if parsed.tzinfo is None:
        return parsed.replace(tzinfo=UTC)
    return parsed


class SQLiteRunStore:
    """Async-compatible SQLite run store with WAL mode and serialized writes."""

    def __init__(self, db_path: str | Path = "eval_runs.db") -> None:
        self._db_target = str(db_path)
        self.db_path = Path(db_path)
        self._write_lock = threading.Lock()
        self._conn_lock = threading.RLock()
        self._loop_locks: WeakKeyDictionary[asyncio.AbstractEventLoop, asyncio.Lock] = (
            WeakKeyDictionary()
        )
        self._conn: sqlite3.Connection | None = None
        self._initialized = False

    async def __aenter__(self) -> Self:
        await self.init_db()
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        await self.close()

    def _get_loop_write_lock(self) -> asyncio.Lock:
        loop = asyncio.get_running_loop()
        lock = self._loop_locks.get(loop)
        if lock is None:
            lock = asyncio.Lock()
            self._loop_locks[loop] = lock
        return lock

    def _get_or_open_conn(self) -> sqlite3.Connection:
        with self._conn_lock:
            if self._conn is None:
                if self._db_target != ":memory:" and not self._db_target.startswith("file:"):
                    self.db_path.parent.mkdir(parents=True, exist_ok=True)
                conn = sqlite3.connect(
                    self._db_target,
                    timeout=5.0,
                    isolation_level=None,
                    check_same_thread=False,
                )
                conn.row_factory = sqlite3.Row
                for pragma in _PRAGMA_STATEMENTS:
                    conn.execute(pragma)
                self._conn = conn
            return self._conn

    def _ensure_schema_sync(self) -> None:
        with self._write_lock:
            conn = self._get_or_open_conn()
            if self._initialized:
                return
            conn.execute("BEGIN IMMEDIATE;")
            try:
                conn.execute(_CREATE_RUNS_TABLE_SQL)
                conn.execute(_CREATE_TRIALS_TABLE_SQL)
                conn.execute(_CREATE_TRIALS_INDEX_SQL)
                conn.execute("COMMIT;")
                self._initialized = True
            except BaseException:
                conn.execute("ROLLBACK;")
                raise

    async def init_db(self) -> None:
        async with self._get_loop_write_lock():
            await asyncio.to_thread(self._ensure_schema_sync)

    def _close_sync(self) -> None:
        with self._write_lock, self._conn_lock:
            if self._conn is not None:
                self._conn.close()
                self._conn = None
                self._initialized = False

    async def close(self) -> None:
        async with self._get_loop_write_lock():
            await asyncio.to_thread(self._close_sync)

    def _save_run_sync(self, summary: RunSummary) -> None:
        self._ensure_schema_sync()
        params = (
            redact_secrets(summary.run_id),
            redact_secrets(summary.git_commit),
            redact_secrets(summary.suite_name),
            redact_secrets(summary.suite_hash),
            summary.created_at_utc.isoformat(),
            json.dumps([redact_secrets(m) for m in summary.models]),
            summary.task_count,
            summary.trials_per_task,
            summary.temperature,
            json.dumps(summary.metrics_by_model, sort_keys=True),
            json.dumps(summary.metrics_by_track, sort_keys=True),
        )
        with self._write_lock, self._conn_lock:
            conn = self._get_or_open_conn()
            conn.execute("BEGIN IMMEDIATE;")
            try:
                conn.execute(_UPSERT_RUN_SQL, params)
                conn.execute("COMMIT;")
            except BaseException:
                conn.execute("ROLLBACK;")
                raise

    async def save_run(self, summary: RunSummary) -> None:
        async with self._get_loop_write_lock():
            await asyncio.to_thread(self._save_run_sync, summary)

    def _save_trial_sync(
        self,
        run_id: str,
        response: ModelResponse,
        grade: GradeResult,
    ) -> None:
        record = TrialRecord(run_id=run_id, track=grade.track, response=response, grade=grade)
        self._ensure_schema_sync()
        clean_run_id = redact_secrets(record.run_id)
        now_iso = datetime.now(UTC).isoformat()
        placeholder_params = (
            clean_run_id,
            "unknown",
            "",
            "unknown",
            now_iso,
            "[]",
            0,
            1,
            0.0,
            "{}",
            "{}",
        )
        trial_params = (
            clean_run_id,
            redact_secrets(record.response.task_id),
            redact_secrets(record.response.model_id),
            record.response.trial_index,
            record.track,
            redact_secrets(record.response.raw_text),
            1 if record.response.streamed else 0,
            record.response.ttft_ms,
            record.response.total_latency_ms,
            record.response.tokens_per_sec,
            json.dumps(record.response.usage.model_dump(mode="json"), sort_keys=True),
            record.response.estimated_usd_cost,
            redact_secrets(record.response.error) if record.response.error is not None else None,
            record.response.timestamp_utc.isoformat(),
            1 if record.grade.passed else 0,
            record.grade.score,
            record.grade.grader_type,
            redact_secrets(record.grade.reason),
            record.grade.execution_ms,
        )
        with self._write_lock, self._conn_lock:
            conn = self._get_or_open_conn()
            conn.execute("BEGIN IMMEDIATE;")
            try:
                conn.execute(_INSERT_PLACEHOLDER_RUN_SQL, placeholder_params)
                conn.execute(_UPSERT_TRIAL_SQL, trial_params)
                conn.execute("COMMIT;")
            except BaseException:
                conn.execute("ROLLBACK;")
                raise

    async def save_trial(
        self,
        run_id: str,
        response: ModelResponse,
        grade: GradeResult,
    ) -> None:
        async with self._get_loop_write_lock():
            await asyncio.to_thread(self._save_trial_sync, run_id, response, grade)

    @staticmethod
    def _row_to_summary(row: sqlite3.Row) -> RunSummary:
        models_raw = cast(list[str], json.loads(str(row["models_json"])))
        metrics_by_model_raw = cast(
            dict[str, dict[str, float]],
            json.loads(str(row["metrics_by_model_json"])),
        )
        metrics_by_track_raw = cast(
            dict[str, dict[TrackType, dict[str, float]]],
            json.loads(str(row["metrics_by_track_json"])),
        )
        return RunSummary(
            run_id=str(row["run_id"]),
            git_commit=str(row["git_commit"]),
            suite_name=str(row["suite_name"]),
            suite_hash=str(row["suite_hash"]),
            created_at_utc=_parse_utc_datetime(str(row["created_at_utc"])),
            models=models_raw,
            task_count=int(row["task_count"]),
            trials_per_task=int(row["trials_per_task"]),
            temperature=float(row["temperature"]),
            metrics_by_model=metrics_by_model_raw,
            metrics_by_track=metrics_by_track_raw,
        )

    @staticmethod
    def _row_to_trial_record(row: sqlite3.Row) -> TrialRecord:
        usage_dict = cast(dict[str, Any], json.loads(str(row["usage_json"])))
        usage = TokenUsage.model_validate(usage_dict)
        track_raw = row["track"]
        track_val = cast(TrackType | None, str(track_raw) if track_raw is not None else None)
        ttft_raw = row["ttft_ms"]
        tps_raw = row["tokens_per_sec"]
        err_raw = row["error"]

        response = ModelResponse(
            task_id=str(row["task_id"]),
            model_id=str(row["model_id"]),
            trial_index=int(row["trial_index"]),
            raw_text=str(row["raw_text"]),
            streamed=bool(int(row["streamed"])),
            ttft_ms=float(ttft_raw) if ttft_raw is not None else None,
            total_latency_ms=float(row["total_latency_ms"]),
            tokens_per_sec=float(tps_raw) if tps_raw is not None else None,
            usage=usage,
            estimated_usd_cost=float(row["estimated_usd_cost"]),
            error=str(err_raw) if err_raw is not None else None,
            timestamp_utc=_parse_utc_datetime(str(row["timestamp_utc"])),
        )
        grade = GradeResult(
            task_id=str(row["task_id"]),
            model_id=str(row["model_id"]),
            trial_index=int(row["trial_index"]),
            track=track_val,
            passed=bool(int(row["passed"])),
            score=float(row["score"]),
            grader_type=cast(GraderType, str(row["grader_type"])),
            reason=str(row["reason"]),
            execution_ms=float(row["execution_ms"]),
        )
        return TrialRecord(
            run_id=str(row["run_id"]),
            track=track_val,
            response=response,
            grade=grade,
        )

    def _get_run_sync(self, run_id: str) -> RunSummary | None:
        self._ensure_schema_sync()
        with self._conn_lock:
            conn = self._get_or_open_conn()
            cursor = conn.execute(_SELECT_RUN_SQL, (run_id,))
            row = cast(sqlite3.Row | None, cursor.fetchone())
        if row is None:
            return None
        return self._row_to_summary(row)

    async def get_run(self, run_id: str) -> RunSummary | None:
        return await asyncio.to_thread(self._get_run_sync, run_id)

    def _list_runs_sync(self, limit: int) -> list[RunSummary]:
        if limit <= 0:
            return []
        self._ensure_schema_sync()
        with self._conn_lock:
            conn = self._get_or_open_conn()
            cursor = conn.execute(_LIST_RUNS_SQL, (limit,))
            rows = cast(list[sqlite3.Row], cursor.fetchall())
        return [self._row_to_summary(row) for row in rows]

    async def list_runs(self, *, limit: int = 50) -> list[RunSummary]:
        return await asyncio.to_thread(self._list_runs_sync, limit)

    def _get_trials_sync(self, run_id: str) -> list[TrialRecord]:
        self._ensure_schema_sync()
        with self._conn_lock:
            conn = self._get_or_open_conn()
            cursor = conn.execute(_SELECT_TRIALS_SQL, (run_id,))
            rows = cast(list[sqlite3.Row], cursor.fetchall())
        return [self._row_to_trial_record(row) for row in rows]

    async def get_trials(self, run_id: str) -> list[TrialRecord]:
        return await asyncio.to_thread(self._get_trials_sync, run_id)

    async def get_trial_pairs(self, run_id: str) -> list[tuple[ModelResponse, GradeResult]]:
        """Return (ModelResponse, GradeResult) pairs for callers needing tuple unpacking."""
        records = await self.get_trials(run_id)
        return [(rec.response, rec.grade) for rec in records]

    def _get_pragmas_sync(self) -> dict[str, str | int]:
        with self._conn_lock:
            conn = self._get_or_open_conn()
            journal_row = conn.execute("PRAGMA journal_mode;").fetchone()
            timeout_row = conn.execute("PRAGMA busy_timeout;").fetchone()
            fk_row = conn.execute("PRAGMA foreign_keys;").fetchone()
        return {
            "journal_mode": str(journal_row[0]).lower() if journal_row is not None else "",
            "busy_timeout": int(timeout_row[0]) if timeout_row is not None else 0,
            "foreign_keys": int(fk_row[0]) if fk_row is not None else 0,
        }

    async def get_pragmas(self) -> dict[str, str | int]:
        """Inspect active SQLite PRAGMA settings on the store connection."""
        return await asyncio.to_thread(self._get_pragmas_sync)

    async def export_jsonl(
        self,
        run_id: str,
        output_path: str | Path | None = None,
    ) -> str:
        """Export all trial records for a run as newline-delimited JSON."""
        records = await self.get_trials(run_id)
        lines = [
            json.dumps(record.model_dump(mode="json"), sort_keys=True)
            for record in records
        ]
        payload = ("\n".join(lines) + "\n") if lines else ""
        if output_path is not None:
            target = Path(output_path)

            def _write() -> None:
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_text(payload, encoding="utf-8")

            await asyncio.to_thread(_write)
        return payload


def _check_run_store_protocol(store: SQLiteRunStore) -> RunStoreProtocol:
    return store
