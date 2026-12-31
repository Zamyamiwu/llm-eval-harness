# Architecture Plan: llm-eval-harness

High-precision LLM evaluation framework across reasoning, systems, context, and safety tracks.

## 1. Immutable Core Contracts (Wave 1)

During Wave 2, all parallel worktrees must treat `src/llm_eval/models.py` and `src/llm_eval/interfaces.py` as immutable contracts:

- **`models.py`**:
  - `TrackType`: `"math_stats"`, `"systems_code"`, `"long_context"`, `"abstention"`.
  - `GraderType`: `"numeric_symbolic"`, `"sandbox_pytest"`, `"json_schema"`, `"abstention_blocked"`, `"llm_judge"`.
  - `MetricKey` / `CANONICAL_METRIC_KEYS`: shared metric schema (`pass_at_1`, `pass_pow_k`, `mean_score`, `error_rate`, `ttft_p50_ms`, `ttft_p95_ms`, `latency_p50_ms`, `latency_p95_ms`, `avg_tokens_per_sec`, `total_usd_cost`, `total_input_tokens`, `total_billable_output_tokens`, `total_reasoning_tokens`).
  - `EvalTask`, `TokenUsage` (with `billable_output_tokens` / `visible_output_tokens` anti-double-billing properties and `cached_input_tokens`), `ModelResponse` (with `streamed` and `ttft_ms <= total_latency_ms`), `GradeResult` (with `track`), `TrialRecord`, `RunSummary` (with `suite_name`, `task_count`, `temperature`, `metrics_by_track`).
  - `redact_secrets(...)` validator scrubs bearer tokens, auth headers, URL query secrets (`?key=`), and API key prefixes from `ModelResponse.error` and `GradeResult.reason`.
  - All models enforce strict validation via `ConfigDict(extra="forbid")`.
- **`interfaces.py`**:
  - `BaseProvider(ABC)`: Asynchronous unified model generator (`model_id`, `async def generate(..., stream=True, max_tokens=None)`).
  - `BaseGrader(ABC)`: Asynchronous grading contract (`grader_type`, `async def grade(...)`) so `llm_judge` can await `BaseProvider` and `sandbox_pytest` can run non-blocking subprocesses without blocking the event loop.
  - `RunStoreProtocol(Protocol)`: Asynchronous persistence and retrieval contract (`init_db`, `close`, `save_run`, `save_trial`, `get_run`, `list_runs`, `get_trials`) compatible with `asyncio.Lock` single-writer serialization.
  - `RunnerProtocol(Protocol)`: Suite execution contract (`async def run_suite(...)`) decoupling CLI wiring from concrete runner implementation.
- **Wave 2 Immutability & File Ownership**: No Wave 2 worktree may modify `src/llm_eval/models.py`, `src/llm_eval/interfaces.py`, `src/llm_eval/__init__.py`, `pyproject.toml`, or `uv.lock`.

---

## 2. Three-Worktree Parallel Split (Wave 2)

```mermaid
flowchart TD
    W1["Wave 1: main\nmodels.py & interfaces.py"] --> BranchA["feat/providers-runner\n(Track Providers & Async Engine)"]
    W1 --> BranchB["feat/graders-benchmarks\n(Graders & Curated Benchmark Suites)"]
    W1 --> BranchC["feat/storage-cli-dashboard\n(SQLite WAL, Typer CLI, HTML Dashboard)"]

    BranchA --> Integration["Wave 3: Integration & End-to-End Suite"]
    BranchB --> Integration
    BranchC --> Integration
```

### Worktree 1: `feat/providers-runner`
- **Owned Paths**: `src/llm_eval/providers/`, `src/llm_eval/runner.py`, `tests/test_providers*.py`, `tests/test_runner*.py`.
- **Scope**:
  - Model providers implementing `BaseProvider`: Gemini (`google-genai`), OpenRouter/Ollama (`httpx`), Mock provider for deterministic tests. Load API keys only via `os.environ` / `SecretStr`; scrub URLs/headers before logging or raising; use streaming when `stream=True` to record true `ttft_ms` (leaving `ttft_ms=None` if non-streaming).
  - Concurrency runner implementing `RunnerProtocol`: Semaphore-limited async execution, retry with jitter, cost estimation using `TokenUsage.billable_output_tokens` and `cached_input_tokens`, canonical `pass_at_1` / `pass_pow_k` / per-track metric aggregation, and trial repetition.
- **Contract Boundary**: Implements `BaseProvider` and `RunnerProtocol`; consumes `BaseGrader` and `RunStoreProtocol`.

### Worktree 2: `feat/graders-benchmarks`
- **Owned Paths**: `src/llm_eval/graders/`, `src/llm_eval/benchmarks.py`, `benchmarks/`, `tests/test_graders*.py`, `tests/test_benchmarks*.py`.
- **Scope**:
  - Graders implementing `BaseGrader` (all populate `GradeResult.track = task.track`):
    - Numeric/symbolic: Restricted AST parser (no `sympy.sympify` or `eval`), enforcing max input length, AST depth, and exponent magnitude bounds to prevent CPU/RAM DoS.
    - Systems code: Async subprocess sandbox (`shell=False`, `env={"PYTEST_DISABLE_PLUGIN_AUTOLOAD": "1"}` with all host secrets stripped, isolated `TemporaryDirectory`, `RLIMIT_CPU`/`RLIMIT_AS`/`RLIMIT_NPROC`/`RLIMIT_FSIZE`/`RLIMIT_NOFILE`, `start_new_session=True` + process-group kill on `task.timeout_sec`, pytest `-p no:cacheprovider --rootdir=<tmp>`) plus strict AST import allowlist and dunder/reflection (`__subclasses__`, `__globals__`, `__builtins__`, `__import__`, `getattr`, `exec`, `eval`, `compile`) rejection.
    - JSON schema validator.
    - Abstention grader.
    - LLM judge grader (awaits injected `BaseProvider.generate(...)`).
  - Curated evaluation suites under `benchmarks/` covering Tracks A-D and suite loader returning `(tasks, suite_hash)`.
- **Contract Boundary**: Implements `BaseGrader` (accepting `BaseProvider` for `llm_judge`), consumes `EvalTask`, `ModelResponse`, returns `GradeResult`.

### Worktree 3: `feat/storage-cli-dashboard`
- **Owned Paths**: `src/llm_eval/storage/`, `src/llm_eval/cli.py`, `src/llm_eval/dashboard/`, `tests/test_storage*.py`, `tests/test_cli*.py`, `tests/test_dashboard*.py`.
- **Scope**:
  - Storage implementation: Async SQLite (`PRAGMA journal_mode=WAL; PRAGMA busy_timeout=5000; PRAGMA foreign_keys=ON;`) with `asyncio.Lock` single-writer serialization and `TrialRecord` retrieval for `eval-compare`.
  - Typer CLI commands: `eval-run`, `eval-compare` (verifying `suite_hash` / `temperature` comparability and computing overall, per-track, and paired task-level deltas from `get_trials`), `eval-report`, `eval-dashboard`.
  - Static HTML/Jinja dashboard with `autoescape=True`, strict `<meta http-equiv="Content-Security-Policy">`, data embedded via `<script type="application/json">` escaping `<`, `>`, `&`, `\u2028`, `\u2029` (as `\u003c`, `\u003e`, `\u0026`, etc.), and `textContent`-only client-side DOM rendering (never `innerHTML`).
- **Contract Boundary**: Implements `RunStoreProtocol`; consumes `RunnerProtocol`, `RunSummary`, `TrialRecord`, `GradeResult`, `ModelResponse`, and `CANONICAL_METRIC_KEYS`.

---

## 3. Verification & CI Workflow
Every worktree must keep `./scripts/verify.sh` passing (`ruff check .`, `mypy src/`, `pytest -q`) before submitting pull requests or merging into `main`.
