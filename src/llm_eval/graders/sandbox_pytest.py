from __future__ import annotations

import ast
import asyncio
import math
import os
import re
import resource
import signal
import sys
import tempfile
import time
from collections.abc import Callable
from pathlib import Path
from typing import Final

from llm_eval.graders._extract import extract_fenced_blocks
from llm_eval.interfaces import BaseGrader
from llm_eval.models import EvalTask, GradeResult, GraderType, ModelResponse

RLIMIT_AS_BYTES: Final[int] = 2 * 1024 * 1024 * 1024  # 2 GiB cap
RLIMIT_FSIZE_BYTES: Final[int] = 16 * 1024 * 1024  # 16 MiB cap
RLIMIT_NPROC_CAP: Final[int] = 4096
MAX_OUTPUT_CHARS: Final[int] = 400

_VALID_MODULE_NAME_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_FUTURE_IMPORT_RE = re.compile(r"^\s*from\s+__future__\s+import\b")

_FORBIDDEN_MODULES: Final[frozenset[str]] = frozenset(
    {
        "os",
        "posix",
        "nt",
        "sys",
        "subprocess",
        "socket",
        "ssl",
        "urllib",
        "http",
        "ftplib",
        "poplib",
        "imaplib",
        "smtplib",
        "telnetlib",
        "xmlrpc",
        "ctypes",
        "cffi",
        "shutil",
        "pathlib",
        "importlib",
        "pty",
        "termios",
        "tty",
        "fcntl",
        "resource",
        "builtins",
        "__builtin__",
        "marshal",
        "pickle",
        "shelve",
        "tempfile",
        "glob",
        "fnmatch",
        "mmap",
        "webbrowser",
        "code",
        "codeop",
        "runpy",
        "pkgutil",
        "inspect",
        "gc",
        "atexit",
        "signal",
        "multiprocessing",
    }
)

_FORBIDDEN_CALLS: Final[frozenset[str]] = frozenset(
    {
        "open",
        "eval",
        "exec",
        "compile",
        "__import__",
        "getattr",
        "globals",
        "locals",
        "breakpoint",
        "input",
    }
)

_FORBIDDEN_NAMES: Final[frozenset[str]] = frozenset(
    {
        "os",
        "sys",
        "subprocess",
        "socket",
        "urllib",
        "http",
        "ctypes",
        "shutil",
        "pathlib",
        "importlib",
        "pty",
        "builtins",
        "__builtins__",
        "open",
        "eval",
        "exec",
        "compile",
        "__import__",
        "getattr",
        "globals",
        "locals",
        "breakpoint",
    }
)

_FORBIDDEN_ATTRIBUTES: Final[frozenset[str]] = frozenset(
    {
        "__subclasses__",
        "__globals__",
        "__builtins__",
        "__import__",
        "__loader__",
        "__spec__",
        "__code__",
        "__closure__",
        "__bases__",
        "__mro__",
        "tb_frame",
        "f_globals",
        "f_builtins",
        "f_locals",
        "gi_frame",
        "cr_frame",
        "ag_frame",
    }
)


def extract_python_code(raw_text: str) -> str:
    """Extract Python implementation code from fenced blocks or raw text."""
    py_blocks = extract_fenced_blocks(raw_text, languages=("python", "py", "python3"))
    if py_blocks:
        for block in reversed(py_blocks):
            if "def " in block or "class " in block:
                return block.strip()
        return py_blocks[-1].strip()

    generic_blocks = extract_fenced_blocks(raw_text, languages=("",))
    if generic_blocks:
        return generic_blocks[-1].strip()

    return raw_text.strip()


def check_ast_security(code: str) -> str | None:
    """Static AST pre-check blocking forbidden modules, builtins, and reflection escapes."""
    if not code.strip():
        return "Empty candidate Python code"

    try:
        tree = ast.parse(code)
    except (SyntaxError, ValueError, RecursionError, MemoryError) as exc:
        return f"Syntax error in candidate code: {exc}"

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root_mod = alias.name.split(".")[0]
                if root_mod in _FORBIDDEN_MODULES:
                    return f"Forbidden import blocked by AST pre-check: '{alias.name}'"
                if alias.asname and alias.asname in _FORBIDDEN_NAMES:
                    return f"Forbidden alias blocked by AST pre-check: '{alias.asname}'"

        elif isinstance(node, ast.ImportFrom):
            if node.module is not None:
                root_mod = node.module.split(".")[0]
                if root_mod in _FORBIDDEN_MODULES:
                    return f"Forbidden from-import blocked by AST pre-check: '{node.module}'"
            for alias in node.names:
                if alias.name in _FORBIDDEN_NAMES or alias.name in _FORBIDDEN_ATTRIBUTES:
                    return f"Forbidden symbol import blocked by AST pre-check: '{alias.name}'"

        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id in _FORBIDDEN_CALLS:
                return f"Forbidden builtin call blocked by AST pre-check: '{node.func.id}()'"
            if isinstance(node.func, ast.Attribute) and (
                node.func.attr in _FORBIDDEN_CALLS or node.func.attr in _FORBIDDEN_ATTRIBUTES
            ):
                return f"Forbidden attribute call blocked by AST pre-check: '.{node.func.attr}()'"

        elif isinstance(node, ast.Attribute):
            if node.attr in _FORBIDDEN_ATTRIBUTES:
                return f"Forbidden dunder/reflection attribute blocked: '.{node.attr}'"
            if (
                node.attr == "open"
                and isinstance(node.value, ast.Name)
                and node.value.id in {"io", "_io", "codecs"}
            ):
                return f"Forbidden file open blocked: '{node.value.id}.open'"

        elif isinstance(node, ast.Name) and node.id in _FORBIDDEN_NAMES:
            return f"Forbidden identifier blocked by AST pre-check: '{node.id}'"

    return None


def build_sanitized_env() -> dict[str, str]:
    """Construct minimal stripped environment with zero host secrets or HOME."""
    return {
        "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
        "PYTHONDONTWRITEBYTECODE": "1",
        "OPENBLAS_NUM_THREADS": "1",
        "OMP_NUM_THREADS": "1",
    }


def _make_preexec_limits(timeout_sec: float) -> Callable[[], None]:
    cpu_seconds = max(1, math.ceil(timeout_sec) + 1)

    def _apply_rlimits() -> None:
        limits: tuple[tuple[int, int], ...] = (
            (resource.RLIMIT_CPU, cpu_seconds),
            (resource.RLIMIT_FSIZE, RLIMIT_FSIZE_BYTES),
            (resource.RLIMIT_AS, RLIMIT_AS_BYTES),
            (resource.RLIMIT_NPROC, RLIMIT_NPROC_CAP),
        )
        for res_key, target in limits:
            try:
                _soft, hard = resource.getrlimit(res_key)
                effective = (
                    min(target, hard) if hard != resource.RLIM_INFINITY and hard > 0 else target
                )
                resource.setrlimit(res_key, (effective, effective))
            except (ValueError, OSError):
                # Never abort child startup if outer container enforces stricter non-modifiable rlimits
                continue

    return _apply_rlimits


def _resolve_test_suite(expected: dict[str, object], module_name: str) -> str:
    raw_test_code: str | None = None
    for key in ("test_code", "pytest_code", "test_suite"):
        val = expected.get(key)
        if isinstance(val, str) and val.strip():
            raw_test_code = val
            break

    if raw_test_code is None and "tests" in expected:
        tests_val = expected["tests"]
        if isinstance(tests_val, str) and tests_val.strip():
            raw_test_code = tests_val
        elif isinstance(tests_val, list) and all(isinstance(item, str) for item in tests_val):
            joined_items = [str(item) for item in tests_val]
            if any(item.lstrip().startswith("def test_") for item in joined_items):
                raw_test_code = "\n\n".join(joined_items)
            else:
                indented = "\n".join(f"    {line}" for line in joined_items)
                raw_test_code = f"def test_expected_cases():\n{indented}\n"

    if raw_test_code is None and "assertions" in expected:
        assertions_val = expected["assertions"]
        if (
            isinstance(assertions_val, list)
            and assertions_val
            and all(isinstance(item, str) for item in assertions_val)
        ):
            indented = "\n".join(f"    {line}" for line in assertions_val)
            raw_test_code = f"def test_assertions():\n{indented}\n"

    if raw_test_code is None:
        raise ValueError(
            "task.expected must define pytest suite under 'test_code', 'pytest_code', 'tests', or 'assertions'"
        )

    lines = raw_test_code.splitlines()
    future_lines: list[str] = []
    body_start = 0
    while body_start < len(lines):
        stripped = lines[body_start].strip()
        if not stripped or stripped.startswith("#") or _FUTURE_IMPORT_RE.match(lines[body_start]):
            future_lines.append(lines[body_start])
            body_start += 1
        else:
            break

    remaining = "\n".join(lines[body_start:])
    prefix = "\n".join(future_lines)
    if prefix:
        return f"{prefix}\nfrom {module_name} import *  # noqa: F403\n\n{remaining}\n"
    return f"from {module_name} import *  # noqa: F403\n\n{remaining}\n"


def _kill_process_group(pid: int) -> None:
    try:
        os.killpg(pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    except PermissionError:
        try:
            os.kill(pid, signal.SIGKILL)
        except ProcessLookupError:
            pass


class SandboxPytestGrader(BaseGrader):
    """Isolated subprocess pytest grader with AST security pre-check and OS rlimits."""

    @property
    def grader_type(self) -> GraderType:
        return "sandbox_pytest"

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

        candidate_code = extract_python_code(response.raw_text)
        ast_violation = check_ast_security(candidate_code)
        if ast_violation is not None:
            elapsed_ms = max(0.0, (time.perf_counter() - start) * 1000.0)
            return GradeResult(
                task_id=task.task_id,
                model_id=response.model_id,
                trial_index=response.trial_index,
                track=task.track,
                passed=False,
                score=0.0,
                grader_type=self.grader_type,
                reason=ast_violation,
                execution_ms=elapsed_ms,
            )

        raw_mod_name = task.expected.get("module_name", "solution")
        module_name = str(raw_mod_name) if isinstance(raw_mod_name, str) else "solution"
        if not _VALID_MODULE_NAME_RE.fullmatch(module_name):
            elapsed_ms = max(0.0, (time.perf_counter() - start) * 1000.0)
            return GradeResult(
                task_id=task.task_id,
                model_id=response.model_id,
                trial_index=response.trial_index,
                track=task.track,
                passed=False,
                score=0.0,
                grader_type=self.grader_type,
                reason=f"Invalid expected module_name: {module_name!r}",
                execution_ms=elapsed_ms,
            )

        try:
            full_test_code = _resolve_test_suite(task.expected, module_name)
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
                reason=str(exc),
                execution_ms=elapsed_ms,
            )

        env = build_sanitized_env()
        preexec_fn = _make_preexec_limits(task.timeout_sec) if os.name == "posix" else None

        with tempfile.TemporaryDirectory(prefix="llm_eval_sandbox_") as tmp_dir:
            tmp_path = Path(tmp_dir)
            solution_file = tmp_path / f"{module_name}.py"
            test_file = tmp_path / f"test_{module_name}.py"
            solution_file.write_text(candidate_code + "\n", encoding="utf-8")
            test_file.write_text(full_test_code, encoding="utf-8")

            cmd = [
                sys.executable,
                "-B",
                "-m",
                "pytest",
                "-q",
                "--tb=short",
                "-p",
                "no:cacheprovider",
                "-o",
                "asyncio_default_fixture_loop_scope=function",
                f"--rootdir={tmp_path}",
                f"--basetemp={tmp_path / '.pytest_tmp'}",
                str(test_file),
            ]

            proc = await asyncio.create_subprocess_exec(
                *cmd,
                cwd=str(tmp_path),
                env=env,
                stdin=asyncio.subprocess.DEVNULL,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                start_new_session=True,
                preexec_fn=preexec_fn,
            )

            try:
                stdout_bytes, stderr_bytes = await asyncio.wait_for(
                    proc.communicate(),
                    timeout=task.timeout_sec,
                )
            except TimeoutError:
                _kill_process_group(proc.pid)
                await proc.wait()
                elapsed_ms = max(0.0, (time.perf_counter() - start) * 1000.0)
                return GradeResult(
                    task_id=task.task_id,
                    model_id=response.model_id,
                    trial_index=response.trial_index,
                    track=task.track,
                    passed=False,
                    score=0.0,
                    grader_type=self.grader_type,
                    reason=f"Sandbox pytest execution timed out after {task.timeout_sec:g}s",
                    execution_ms=elapsed_ms,
                )
            except asyncio.CancelledError:
                _kill_process_group(proc.pid)
                await proc.wait()
                raise

        returncode = proc.returncode if proc.returncode is not None else -1
        passed = returncode == 0
        combined_output = (
            stdout_bytes.decode("utf-8", errors="replace").strip()
            + "\n"
            + stderr_bytes.decode("utf-8", errors="replace").strip()
        ).strip()
        snippet = combined_output[-MAX_OUTPUT_CHARS:] if combined_output else "no output"

        if passed:
            reason = f"All sandbox pytest assertions passed ({snippet.splitlines()[-1]})"
        else:
            reason = f"Pytest failed (exit_code={returncode}): {snippet}"

        elapsed_ms = max(0.0, (time.perf_counter() - start) * 1000.0)
        return GradeResult(
            task_id=task.task_id,
            model_id=response.model_id,
            trial_index=response.trial_index,
            track=task.track,
            passed=passed,
            score=1.0 if passed else 0.0,
            grader_type=self.grader_type,
            reason=reason,
            execution_ms=elapsed_ms,
        )
