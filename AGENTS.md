# Agent Operating Rules & Governance

This repository adheres to strict multi-agent engineering discipline, model routing policies, and security guardrails.

## 1. Model Routing Policy

- **Gemini Flash (`Flash`)**:
  - Boilerplate, file scaffoldings, linting, formatting, simple bug fixes, test runs, and `./scripts/verify.sh` verification loops.
- **Gemini Carbon (`Carbon`)**:
  - Wave 2 core implementations (providers, runner orchestration, graders, storage engine, CLI, and dashboard logic).
- **Gemini Neon (`Neon`)**:
  - Architecture plan reviews, Track A-D benchmark authoring/curation, and Pull Request security audits **ONLY**.

## 2. Mandatory Security Guardrails

All code written across all branches/worktrees MUST adhere to the following guardrails:

1. **Numeric/Symbolic Parsing**:
   - **NEVER** use `sympy.sympify()` or raw `eval()` on untrusted strings.
   - Use `ast.literal_eval` or a restricted token-whitelisted parser with exact mathematical grammars.
2. **Subprocess Isolation (Track B Systems Code)**:
   - Sandboxed execution MUST strip environment variables (`env={}`).
   - Subprocesses MUST run inside an isolated temporary directory (`tempfile.TemporaryDirectory`).
   - Execution MUST enforce OS resource limits via `resource.setrlimit` (CPU time, RAM/address space, max processes).
   - Python code execution MUST enforce an AST blocklist blocking forbidden modules and builtins (including `socket`, `ctypes`, `subprocess`, `os.system`, `pty`).
3. **API Keys & Secrets**:
   - **NEVER** store API keys, tokens, or credentials in Pydantic models, persistent storage, or log messages.
   - Always load from `os.environ` or wrap in `pydantic.SecretStr`.
   - Scrub error messages and network trace logs with regex to redact any potential keys or bearer tokens before logging or raising.
4. **Dashboard Security**:
   - Static HTML / Jinja template rendering MUST enforce `autoescape=True`.
   - When injecting data into inline `<script>` tags, JSON strings MUST escape `</` as `<\/` (e.g. `s.replace("</", "<\\/")`) to prevent script injection/XSS.
5. **Storage & Concurrency**:
   - SQLite connections MUST enforce `PRAGMA journal_mode=WAL; PRAGMA busy_timeout=5000;`.
   - Single-writer operations MUST be serialized using an asynchronous lock (`asyncio.Lock`) or connection pooling queue to prevent database lock contention.
6. **Dependency & Lockfile Integrity**:
   - Always run commands with `uv run --frozen` inside Git worktrees to prevent conflicting updates to `uv.lock`.

## 3. Completion Rule

- **No agent reports completion without `./scripts/verify.sh` returning `STATUS: PASS`.**
- Agents must never dump raw logs into task handoff messages; use the standardized 10-line summary format specified in `.agents/skills/eval-verify/SKILL.md`.
