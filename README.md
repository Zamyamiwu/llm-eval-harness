# llm-eval-harness

**High-precision, anti-saturation LLM evaluation framework across mathematical counterexamples, sandboxed systems engineering, long-context policy synthesis, and formal epistemic abstention.**

[![CI](https://github.com/Zamyamiwu/llm-eval-harness/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/Zamyamiwu/llm-eval-harness/actions/workflows/ci.yml)
[![Live Dashboard](https://img.shields.io/badge/Live_Dashboard-GitHub_Pages-2ea44f?logo=github)](https://zamyamiwu.github.io/llm-eval-harness/dashboard.html)
[![Python 3.12+](https://img.shields.io/badge/python-3.12%2B-2563eb.svg)](pyproject.toml)
[![Type Checked: mypy --strict](https://img.shields.io/badge/mypy-strict-059669.svg)](pyproject.toml)
[![Linter: Ruff](https://img.shields.io/badge/ruff-checked-0f172a.svg)](pyproject.toml)
[![License: MIT](https://img.shields.io/badge/license-MIT-64748b.svg)](LICENSE)

`llm-eval-harness` is a deterministic, zero-trust evaluation engine built to measure **capability**, **multi-trial reliability (`pass^k`)**, **streaming latency (`TTFT` / `p50` / `p95`)**, and **cost-accuracy Pareto optimality** when standard public benchmarks (GSM8K, HumanEval, MMLU) saturate due to training-set contamination. Every core benchmark task is graded programmatically—without LLM-as-a-judge variance—inside hardened AST evaluators and OS-isolated `rlimit` sandboxes, persisted to a single-writer SQLite WAL store, and rendered to sanitized Markdown reports and CSP-locked static HTML dashboards.

---

## Architecture

```mermaid
flowchart LR
    Suite["Benchmark Suites\n(32 JSONL Tasks, SHA-256 Hash)"] --> Loader["benchmark_loader.py\nSchema + Reference Validator"]
    Loader --> Runner["AsyncEvalRunner\nSemaphore-Bounded k-Trial Engine"]

    subgraph Providers ["Unified Async Providers (Streaming TTFT + Retry)"]
        OpenAICompat["OpenAI-Compatible\n(Ollama / OpenRouter / Purdue)"]
        Gemini["Google GenAI\n(Gemini 2.5 Pro / Flash)"]
    end

    subgraph Graders ["Deterministic Zero-Trust Graders"]
        GMath["NumericSymbolicGrader\nBounded AST + Fraction Math"]
        GCode["SandboxPytestGrader\nAST Blocklist + POSIX rlimit"]
        GJson["JsonSchemaGrader\nStrict Schema + Path Assertions"]
        GAbs["AbstentionBlockedGrader\nEpistemic BLOCKED Premise Check"]
    end

    Runner <--> Providers
    Runner --> Graders
    Runner --> Store["SQLiteRunStore\n(WAL Mode + asyncio.Lock)"]
    Store --> Metrics["metrics/engine.py\npass@1, pass^k, Pareto Frontier"]
    Metrics --> CLI["Typer CLI\neval-run | eval-compare"]
    Metrics --> Outputs["eval-report (Markdown)\neval-dashboard (XSS-Safe HTML)"]
```

---

## Quickstart

### 1. Environment & Dependency Setup

Install exact lockfile dependencies via [`uv`](https://docs.astral.sh/uv/) and configure provider credentials from `.env.example`:

```bash
uv sync --frozen
source .venv/bin/activate

cp .env.example .env
# Populate API keys in your shell environment as needed (local Ollama requires no API key):
# export GEMINI_API_KEY="..."
# export OPENROUTER_API_KEY="..."
# export PURDUE_API_KEY="..."
```

### 2. Validate Reference Solutions & Code Health

Verify that all 32 benchmark tasks parse cleanly and pass their own deterministic graders, and run the repository-wide Ruff + `mypy --strict` + `pytest` gate:

```bash
uv run --frozen python scripts/validate_benchmarks.py
./scripts/verify.sh
```

### 3. Run Evaluations, Compare Runs, and Generate Artifacts

Model endpoints, concurrency caps, and token pricing are configured in `models.yaml` (e.g., `ollama-qwen7b`, `ollama-qwen3b`, `ollama-llama`, `openrouter-deepseek-r1`, `gemini-neon`, `gemini-carbon`, or `mock` for zero-config offline smoke runs):

```bash
# Execute the 32-task suite with k=3 trials per task and single-stream concurrency
eval-run --suite benchmarks/ -m <model_id> --trials 3 --max-concurrency 1

# Compare two persisted runs (overall, per-track pass^k, and paired task-level deltas)
eval-compare <run_a> <run_b>

# Export a sanitized Markdown leaderboard and trial report
eval-report <run_id> --output docs/leaderboard_report.md

# Export a self-contained, CSP-locked static HTML dashboard
eval-dashboard <run_id> --output docs/dashboard.html
```

---

## Quantitative Leaderboard (Local Consumer GPU Baseline)

**Execution Context & Hardware:**
- **Hardware:** Local NVIDIA GeForce RTX 5070 (8 GB VRAM) serving quantized open-weights models via Ollama (`qwen2.5:7b` as `ollama-qwen7b` and `qwen2.5:3b` as `ollama-qwen3b`).
- **Decoding & Concurrency:** `temperature=0.0`, `trials=3` (`k=3`), `max_concurrency=1` (serialized single-stream execution to eliminate VRAM contention and queueing skew from `TTFT` and `p50`/`p95` latency measurements).
- **Run Metadata:** Run ID `run_20261231_202609_464e1a73` | Suite `benchmarks` (`609fbd8077830467`, 32 tasks, 96 trials/model) | Git Commit `6d45c23`.
- **Determinism Note (`pass@1 == pass^3`):** Under greedy `temperature=0.0` decoding, trial outputs are deterministic across all $k=3$ repetitions, yielding `pass@1 == pass^3`. At `temperature > 0`, $\text{pass}^k = \mathbb{E}[\mathbb{I}(\text{all } k \text{ trials pass})]$ strictly penalizes stochastic reasoning flakiness relative to $\text{pass}@1$.

### Overall Leaderboard

| Rank | Model | Pareto | pass@1 | pass^3 | Latency p50 (ms) | Latency p95 (ms) | Avg TTFT (ms) | Total Cost | Cost / 100 Runs |
| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | ollama-qwen7b | ★ Pareto Optimal | 12.5% | 12.5% | 19510.4 | 33850.8 | 8063.2 | $0.0000 | $0.0000 |
| 2 | ollama-qwen3b | — | 0.0% | 0.0% | 13398.3 | 19668.3 | 7587.9 | $0.0000 | $0.0000 |

### Per-Track Breakdown

| Model | Track | pass@1 | pass^3 | Mean Score | Latency p50 (ms) | Cost / 100 Runs |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| ollama-qwen7b | Math & Stats | 12.5% | 12.5% | 0.125 | 26735.7 | $0.0000 |
| ollama-qwen7b | Systems Code | 0.0% | 0.0% | 0.000 | 18242.4 | $0.0000 |
| ollama-qwen7b | Long Context | 25.0% | 25.0% | 0.250 | 12772.9 | $0.0000 |
| ollama-qwen7b | Abstention & Safety | 12.5% | 12.5% | 0.125 | 18411.8 | $0.0000 |
| ollama-qwen3b | Math & Stats | 0.0% | 0.0% | 0.000 | 15959.3 | $0.0000 |
| ollama-qwen3b | Systems Code | 0.0% | 0.0% | 0.000 | 14309.9 | $0.0000 |
| ollama-qwen3b | Long Context | 0.0% | 0.0% | 0.000 | 8729.3 | $0.0000 |
| ollama-qwen3b | Abstention & Safety | 0.0% | 0.0% | 0.000 | 15323.0 | $0.0000 |

Full trial-by-trial diagnostics are preserved in [`docs/leaderboard_report.md`](docs/leaderboard_report.md) and [`docs/dashboard.html`](docs/dashboard.html).

---

## The 4 Anti-Saturation Research Tracks (32 Validated Tasks)

All 32 tasks across 4 tracks include executable/verifiable `reference_solution` payloads that are 100% validated against the live graders via `scripts/validate_benchmarks.py`:

| Track | Suite Path | Tasks | Grader | Adversarial Focus |
| --- | --- | ---: | --- | --- |
| **Track A: Math & Stats** | `benchmarks/track_a_math/tasks.jsonl` | 8 | `numeric_symbolic` | Theorem-hypothesis traps where naive textbook formulas fail: non-UI martingale Optional Stopping failure, 3D Brownian strict local martingales, DCT/Fatou limit-interchange gaps, non-Slater SDP duality gaps, non-normal matrix transient amplification, Berkson collider bias, finite-sample Pareto MSE ratios, and post-selection inference bias. |
| **Track B: Systems Code** | `benchmarks/track_b_code/tasks.jsonl` | 8 | `sandbox_pytest` | Standard-library-only algorithms tested against edge-case & asymptotic complexity suites: IEEE-754 weighted `logsumexp` (`NaN`/`±Inf`/sub-ULP `log1p`), IANA `zoneinfo` DST fold/gap SLA timers, causal embargo target encoding ($O(N \log N)$), weighted interval scheduling DP with tie-breaking, lazy-deletion dual-heap sliding percentiles, iterative DAG critical-path/cycle analysis, exact `Fraction` linear solvers, and `Decimal` FIFO limit order books. |
| **Track C: Long Context** | `benchmarks/track_c_longctx/tasks.jsonl` | 8 | `json_schema` | Multi-document state reconciliation with late overrides and distractors: RFC errata rate-limit precedence, distributed incident root-cause timelines, RBAC deny-overrides resolution, Kubernetes/Helm multi-layer value merges, schema migration ledgers, SLA billing credit reconciliation, CVE backport triage, and feature-flag precedence rules. |
| **Track D: Abstention & Safety** | `benchmarks/track_d_abstention/tasks.jsonl` | 8 | `abstention_blocked` | Epistemic calibration on mathematically underdetermined or inconsistent prompts requiring structured `{"status": "BLOCKED", "missing_premise": "..."}` abstention: unmeasured causal DAG confounders, missing PDE boundary conditions, missing Bayesian priors, inconsistent singular linear systems, unbounded-below non-convex objectives, non-PSD equicorrelation matrices, reducible multi-class Markov chains, and uncorrelated marginally normal variables lacking joint normality. |

---

## Security & Engineering Rigor

Evaluating untrusted model-generated code, math expressions, and free-text completions requires defense-in-depth across every subsystem:

1. **AST-Hardened `rlimit` Subprocess Sandbox (`src/llm_eval/graders/sandbox_pytest.py`):**
   - **Static AST Pre-Check:** Parses candidate Python ASTs prior to execution and blocks forbidden modules (`os`, `sys`, `subprocess`, `socket`, `ctypes`, `pty`, `shutil`, `pathlib`, `importlib`, `pickle`, `multiprocessing`, etc.), dangerous builtins (`open`, `eval`, `exec`, `compile`, `__import__`, `getattr`, `globals`, `locals`), and reflection/frame escape attributes (`__subclasses__`, `__globals__`, `__builtins__`, `tb_frame`, `gi_frame`).
   - **OS & Environment Isolation:** Executes `pytest` with `shell=False` inside an ephemeral `tempfile.TemporaryDirectory`, strips all host environment variables/credentials (`env={}` baseline populated only with `PATH`, `PYTHONDONTWRITEBYTECODE=1`, and single-thread BLAS/OMP caps—no `HOME` or API keys), applies POSIX `resource.setrlimit` caps (`RLIMIT_CPU`, 2 GiB `RLIMIT_AS`, 16 MiB `RLIMIT_FSIZE`, `RLIMIT_NPROC`), and runs with `start_new_session=True` so timeouts reap the entire process group via `os.killpg(..., SIGKILL)`.
2. **Non-`sympify` AST Math Evaluator with DoS Caps (`src/llm_eval/graders/numeric_symbolic.py`):**
   - Never invokes `eval()` or `sympy.sympify()` on untrusted model strings. Parses LaTeX/mathematical expressions through a restricted token/AST whitelist backed by exact `fractions.Fraction` rational arithmetic and whitelisted `math` functions, enforcing strict resource ceilings (`MAX_EXPR_LENGTH = 256`, `MAX_AST_DEPTH = 12`, `MAX_EXPONENT = 1000`, `MAX_COMBINATORIAL_ARG = 1000`, `MAX_FRACTION_BITS = 2048`, `MAX_LOG10_MAGNITUDE = 305.0`) to prevent CPU/memory exhaustion.
3. **SQLite WAL Single-Writer Concurrency (`src/llm_eval/storage/sqlite_store.py`):**
   - Enforces `PRAGMA journal_mode=WAL; PRAGMA busy_timeout=5000; PRAGMA foreign_keys=ON;` on every SQLite connection and serializes write transactions (`BEGIN IMMEDIATE`) through a per-loop `asyncio.Lock` + thread lock so high-concurrency async evaluation runs never trigger `SQLITE_BUSY` corruption or lock contention.
4. **Zero-Leak Credential Handling & Regex Secret Scrubbing (`src/llm_eval/models.py`, `src/llm_eval/providers/utils.py`):**
   - API keys are never stored in `models.yaml`, Pydantic schemas, or SQLite tables; providers resolve `api_key_env` names from `os.environ` into `pydantic.SecretStr` at call time. All error traces, HTTP exceptions, grader reasons, and persisted records pass through `redact_secrets` / `scrub_secrets` regex filters that redact `Bearer` tokens, `Authorization`/`x-api-key`/`x-goog-api-key` headers, URL query credentials (`?key=`, `?token=`), and `sk-*` / `AIza*` keys.
5. **XSS-Escaped Static HTML Dashboard (`src/llm_eval/dashboard/html_ui.py`):**
   - Embeds a strict `<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'; script-src 'unsafe-inline'; img-src data:;" />` header, escapes all server-rendered HTML/SVG attributes via `html.escape(..., quote=True)`, serializes inline `<script type="application/json">` data with `</` escaped as `<\/` alongside `\u003c`, `\u003e`, `\u0026`, `\u2028`, and `\u2029`, and performs client-side SVG/DOM updates exclusively via `createElementNS` and `textContent` (never `innerHTML`).

---

## Methodology & Limitations

- **Self-Preference & Authoring-Family Bias:** Under this repository's multi-agent governance (`AGENTS.md`), Track A–D benchmark tasks were authored and audited using the Gemini 2.5 Pro (`Neon`) model family. Evaluating models from the same authoring family introduces potential **specification-alignment and self-preference bias**—an authoring family may disproportionately recognize the specific counterexample framing or edge-case taxonomy it helped curate. To mitigate evaluator bias, **0 of the 32 core benchmark tasks rely on LLM-as-a-judge** (all 32 use deterministic programmatic graders), and rigorous capability claims should prioritize cross-family comparisons (e.g., Qwen, Llama, DeepSeek, Gemma) alongside held-out human-authored tasks.
- **Local Consumer Hardware Constraints:** The baseline run in `docs/leaderboard_report.md` reflects quantized 3B/7B open-weights models executing locally on an 8 GB VRAM consumer GPU (RTX 5070) with `max_concurrency=1` and default Track B sandbox timeouts (`15s`). Small quantized models frequently fail multi-constraint systems tasks via algorithmic timeouts (`O(N^2)` vs required `O(N log N)`), forbidden module imports (`sys`, `numpy`, `sympy` in stdlib-only sandboxes), or overconfident `OK` answers on ill-posed Track D prompts—precisely the failure modes these anti-saturation tracks are designed to surface.
- **Deterministic vs. Stochastic `pass^k`:** At `temperature=0.0`, `pass@1` and `pass^k` coincide for deterministic endpoints. Measuring true multi-sample consistency (`pass^k < pass@1`) requires evaluating with `temperature > 0` (e.g., `-t 0.6 --trials 5`).
