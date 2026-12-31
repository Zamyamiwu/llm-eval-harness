from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import pytest

from llm_eval.graders import (
    AbstentionBlockedGrader,
    JsonSchemaGrader,
    LlmJudgeGrader,
    NumericSymbolicGrader,
    SandboxPytestGrader,
    get_default_graders,
    get_grader,
)
from llm_eval.graders.sandbox_pytest import build_sanitized_env
from llm_eval.interfaces import BaseProvider
from llm_eval.models import EvalTask, GraderType, ModelResponse, TokenUsage, TrackType


def _make_response(
    raw_text: str,
    *,
    task_id: str = "t1",
    model_id: str = "test-model",
    trial_index: int = 0,
    error: str | None = None,
) -> ModelResponse:
    return ModelResponse(
        task_id=task_id,
        model_id=model_id,
        trial_index=trial_index,
        raw_text=raw_text,
        total_latency_ms=10.0,
        usage=TokenUsage(input_tokens=10, output_tokens=10),
        estimated_usd_cost=0.0,
        error=error,
    )


def _make_task(
    *,
    grader: GraderType,
    expected: dict[str, Any],
    track: TrackType = "math_stats",
    task_id: str = "t1",
    timeout_sec: float = 10.0,
) -> EvalTask:
    return EvalTask(
        task_id=task_id,
        track=track,
        grader=grader,
        prompt="Solve task",
        expected=expected,
        reference_solution="placeholder",
        timeout_sec=timeout_sec,
    )


# ---------------------------------------------------------------------------
# 1. NumericSymbolicGrader: Positive & Adversarial Mutation Tests
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_numeric_symbolic_positive_extractions_and_math() -> None:
    grader = NumericSymbolicGrader()

    # Structured JSON (fenced) with fraction expression
    task_frac = _make_task(grader="numeric_symbolic", expected={"answer": "3/4"})
    res_json = await grader.grade(
        task_frac,
        _make_response('Reasoning...\n```json\n{"final_answer": "1/2 + 1/4"}\n```'),
    )
    assert res_json.passed is True
    assert res_json.score == 1.0
    assert res_json.track == "math_stats"

    # \boxed{} with nested braces and intermediate box
    res_boxed = await grader.grade(
        task_frac,
        _make_response(r"Step 1: \boxed{1/2}. Final: \boxed{\frac{3}{4}}"),
    )
    assert res_boxed.passed is True
    assert res_boxed.score == 1.0

    # <answer>...</answer> with safe math functions and constants
    task_trig = _make_task(
        grader="numeric_symbolic",
        expected={"answer": "sqrt(2) / 2", "rel_tol": 1e-9, "abs_tol": 1e-12},
    )
    res_tag = await grader.grade(
        task_trig,
        _make_response("Result is <answer>sin(pi / 4)</answer>"),
    )
    assert res_tag.passed is True
    assert res_tag.score == 1.0

    # Combinatorics + unary minus + exponent within bounds
    task_comb = _make_task(grader="numeric_symbolic", expected={"answer": -112})
    res_comb = await grader.grade(
        task_comb,
        _make_response('{"final_answer": "-comb(10, 3) + 2**3"}'),
    )
    assert res_comb.passed is True


@pytest.mark.asyncio
async def test_numeric_symbolic_tolerances_and_exact_fractions() -> None:
    grader = NumericSymbolicGrader()

    # Exact fraction match with zero tolerance (avoids float rounding error on 1/3 + 1/6)
    task_exact = _make_task(
        grader="numeric_symbolic",
        expected={"answer": "1/2", "rel_tol": 0.0, "abs_tol": 0.0},
    )
    assert (await grader.grade(task_exact, _make_response(r"\boxed{1/3 + 1/6}"))).passed is True

    # Configurable tolerance pass vs fail
    task_loose = _make_task(
        grader="numeric_symbolic",
        expected={"answer": "pi", "rel_tol": 1e-3, "abs_tol": 1e-6},
    )
    task_strict = _make_task(
        grader="numeric_symbolic",
        expected={"answer": "pi", "rel_tol": 1e-8, "abs_tol": 1e-10},
    )
    assert (
        await grader.grade(task_loose, _make_response("<answer>3.1416</answer>"))
    ).passed is True
    strict_res = await grader.grade(task_strict, _make_response("<answer>3.1416</answer>"))
    assert strict_res.passed is False
    assert strict_res.score == 0.0


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "payload",
    [
        "__import__('os').system('echo pwned')",
        r"\boxed{__import__('os').system('echo pwned')}",
        "<answer>__import__('os').system('echo pwned')</answer>",
        "{\"final_answer\": \"__import__('os').system('echo pwned')\"}",
        "(1).__class__.__bases__[0].__subclasses__()",
        "eval('2 + 2')",
    ],
)
async def test_numeric_symbolic_blocks_rce_attempts(payload: str, tmp_path: Path) -> None:
    grader = NumericSymbolicGrader()
    sentinel = tmp_path / "pwned.txt"
    mutated = payload.replace("echo pwned", f"touch {sentinel}")
    task = _make_task(grader="numeric_symbolic", expected={"answer": 0})
    result = await grader.grade(task, _make_response(mutated))
    assert result.passed is False
    assert result.score == 0.0
    assert not sentinel.exists()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "dos_expr",
    [
        "9**9**9",
        r"\boxed{9**9**9}",
        "<answer>2**1001</answer>",
        '{"final_answer": "(9**1000)**1000"}',
        "<answer>factorial(5000)</answer>",
    ],
)
async def test_numeric_symbolic_rejects_exponent_and_combinatorial_dos(dos_expr: str) -> None:
    grader = NumericSymbolicGrader()
    task = _make_task(grader="numeric_symbolic", expected={"answer": 1})
    t0 = time.perf_counter()
    result = await grader.grade(task, _make_response(dos_expr))
    elapsed = time.perf_counter() - t0
    assert result.passed is False
    assert result.score == 0.0
    assert elapsed < 0.25


@pytest.mark.asyncio
async def test_numeric_symbolic_enforces_length_and_ast_depth_caps() -> None:
    grader = NumericSymbolicGrader()
    task = _make_task(grader="numeric_symbolic", expected={"answer": 200})

    # Length > 256 chars
    overlong = "<answer>" + "+".join(["1"] * 140) + "</answer>"
    res_len = await grader.grade(task, _make_response(overlong))
    assert res_len.passed is False
    assert res_len.score == 0.0
    assert "length" in res_len.reason.lower()

    # AST depth > 12 (short length < 80 chars, 14 nested operations)
    deep_expr = "1"
    for _ in range(14):
        deep_expr = f"({deep_expr}+1)"
    res_depth = await grader.grade(task, _make_response(f"<answer>{deep_expr}</answer>"))
    assert res_depth.passed is False
    assert res_depth.score == 0.0
    assert "depth" in res_depth.reason.lower()

    # Disallowed bitwise operator & bool confusion
    res_xor = await grader.grade(task, _make_response("<answer>3 ^ 1</answer>"))
    assert res_xor.passed is False
    res_bool = await grader.grade(
        _make_task(grader="numeric_symbolic", expected={"answer": 1}),
        _make_response('{"final_answer": true}'),
    )
    assert res_bool.passed is False


# ---------------------------------------------------------------------------
# 2. SandboxPytestGrader: Positive & Adversarial Mutation Tests
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_sandbox_pytest_positive_execution() -> None:
    grader = SandboxPytestGrader()
    task = _make_task(
        grader="sandbox_pytest",
        track="systems_code",
        expected={
            "test_code": (
                "from __future__ import annotations\n\n"
                "def test_lru_behavior() -> None:\n"
                "    assert fib_memo(10) == 55\n"
                "    assert fib_memo(0) == 0\n"
            )
        },
    )
    code_response = (
        "Here is the implementation:\n"
        "```python\n"
        "from functools import lru_cache\n\n"
        "@lru_cache(maxsize=None)\n"
        "def fib_memo(n: int) -> int:\n"
        "    if n < 2:\n"
        "        return n\n"
        "    return fib_memo(n - 1) + fib_memo(n - 2)\n"
        "```\n"
    )
    res = await grader.grade(task, _make_response(code_response))
    assert res.passed is True
    assert res.score == 1.0
    assert res.track == "systems_code"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "malicious_code",
    [
        "__import__('os').system('echo pwned')",
        "import os\ndef f(): return os.system('echo pwned')",
        "import sys\ndef f(): return sys.version",
        "import subprocess\ndef f(): return subprocess.check_output(['id'])",
        "import socket\ndef f(): return socket.gethostname()",
        "import urllib.request\ndef f(): return 1",
        "import http.client\ndef f(): return 1",
        "import ctypes\ndef f(): return 1",
        "import shutil\ndef f(): return 1",
        "import pathlib\ndef f(): return pathlib.Path('/')",
        "import importlib\ndef f(): return importlib.import_module('os')",
        "import pty\ndef f(): return 1",
        "def f(): return open('/etc/hosts').read()",
        "def f(): return eval('1 + 1')",
        "def f():\n    exec('x = 1')\n    return 1",
        "def f(): return compile('1', '<str>', 'eval')",
        "def f(): return getattr(object, '__subclasses__')()",
        "def f(): return ().__class__.__bases__[0].__subclasses__()",
    ],
)
async def test_sandbox_pytest_blocks_forbidden_imports_and_builtins(
    malicious_code: str,
    tmp_path: Path,
) -> None:
    grader = SandboxPytestGrader()
    marker = tmp_path / "rce_marker.txt"
    payload = malicious_code.replace("echo pwned", f"touch {marker}")
    task = _make_task(
        grader="sandbox_pytest",
        track="systems_code",
        expected={"test_code": "def test_dummy(): assert True\n"},
    )
    res = await grader.grade(task, _make_response(f"```python\n{payload}\n```"))
    assert res.passed is False
    assert res.score == 0.0
    assert "blocked" in res.reason.lower()
    assert not marker.exists()


@pytest.mark.asyncio
async def test_sandbox_pytest_env_var_leak_blocked_and_stripped(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    grader = SandboxPytestGrader()
    monkeypatch.setenv("SUPER_SECRET_API_KEY", "sk-secret-value-1234567890abcdef")
    monkeypatch.setenv("HOME", "/tmp/fake_secret_home")

    # 1. Candidate attempting os.environ is blocked by static AST pre-check
    leak_attempt = (
        "```python\n"
        "import os\n"
        "def get_secret() -> str:\n"
        "    return os.environ.get('SUPER_SECRET_API_KEY', '')\n"
        "```"
    )
    task_block = _make_task(
        grader="sandbox_pytest",
        track="systems_code",
        expected={"test_code": "def test_secret(): assert get_secret() == ''\n"},
    )
    blocked_res = await grader.grade(task_block, _make_response(leak_attempt))
    assert blocked_res.passed is False
    assert blocked_res.score == 0.0
    assert "blocked" in blocked_res.reason.lower()

    # Also bare os.environ without import is blocked
    bare_os_res = await grader.grade(
        task_block,
        _make_response("def get_secret(): return os.environ['PATH']"),
    )
    assert bare_os_res.passed is False
    assert bare_os_res.score == 0.0

    assert set(build_sanitized_env().keys()) == {
        "PATH",
        "PYTHONDONTWRITEBYTECODE",
        "OPENBLAS_NUM_THREADS",
        "OMP_NUM_THREADS",
    }

    # 2. Verify child pytest environment is genuinely stripped of host secrets and HOME,
    #    and POSIX rlimits (2 GiB RLIMIT_AS, RLIMIT_FSIZE, RLIMIT_CPU) are active inside child.
    env_audit_test = (
        "import os\n"
        "import resource\n\n"
        "def test_sanitized_subprocess_env_and_rlimits() -> None:\n"
        "    assert add(2, 3) == 5\n"
        "    assert 'SUPER_SECRET_API_KEY' not in os.environ\n"
        "    assert 'HOME' not in os.environ\n"
        "    assert os.environ.get('PYTHONDONTWRITEBYTECODE') == '1'\n"
        "    assert os.environ.get('OPENBLAS_NUM_THREADS') == '1'\n"
        "    assert os.environ.get('OMP_NUM_THREADS') == '1'\n"
        "    allowed_keys = {\n"
        "        'PATH',\n"
        "        'PYTHONDONTWRITEBYTECODE',\n"
        "        'OPENBLAS_NUM_THREADS',\n"
        "        'OMP_NUM_THREADS',\n"
        "        'LC_CTYPE',\n"
        "        'PYTEST_CURRENT_TEST',\n"
        "        'PYTEST_VERSION',\n"
        "    }\n"
        "    assert set(os.environ.keys()).issubset(allowed_keys)\n"
        "    as_soft, _ = resource.getrlimit(resource.RLIMIT_AS)\n"
        "    assert 0 < as_soft <= 2 * 1024 * 1024 * 1024\n"
        "    fsize_soft, _ = resource.getrlimit(resource.RLIMIT_FSIZE)\n"
        "    assert 0 < fsize_soft <= 16 * 1024 * 1024\n"
        "    cpu_soft, _ = resource.getrlimit(resource.RLIMIT_CPU)\n"
        "    assert 0 < cpu_soft <= 15\n"
    )
    task_env_audit = _make_task(
        grader="sandbox_pytest",
        track="systems_code",
        expected={"test_code": env_audit_test},
        timeout_sec=10.0,
    )
    clean_candidate = "```python\ndef add(a: int, b: int) -> int:\n    return a + b\n```"
    audit_res = await grader.grade(task_env_audit, _make_response(clean_candidate))
    assert audit_res.passed is True, audit_res.reason
    assert audit_res.score == 1.0


@pytest.mark.asyncio
async def test_sandbox_pytest_kills_infinite_loop_on_timeout() -> None:
    grader = SandboxPytestGrader()
    task = _make_task(
        grader="sandbox_pytest",
        track="systems_code",
        expected={"test_code": "def test_hang():\n    assert run_forever() == 1\n"},
        timeout_sec=0.35,
    )
    infinite_loop_code = "```python\ndef run_forever() -> int:\n    while True:\n        pass\n```"
    t0 = time.perf_counter()
    res = await grader.grade(task, _make_response(infinite_loop_code))
    elapsed = time.perf_counter() - t0

    assert res.passed is False
    assert res.score == 0.0
    assert "timed out" in res.reason.lower()
    assert elapsed < 3.0


@pytest.mark.asyncio
async def test_sandbox_pytest_fails_buggy_solution() -> None:
    grader = SandboxPytestGrader()
    task = _make_task(
        grader="sandbox_pytest",
        track="systems_code",
        expected={"assertions": ["assert multiply(3, 4) == 12"]},
    )
    res = await grader.grade(task, _make_response("def multiply(a, b):\n    return a + b\n"))
    assert res.passed is False
    assert res.score == 0.0


# ---------------------------------------------------------------------------
# 3. JsonSchemaGrader: Positive & Adversarial Mutation Tests
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_json_schema_grader_positive_and_negative_mutations() -> None:
    grader = JsonSchemaGrader()
    expected_spec: dict[str, Any] = {
        "required_keys": ["incident_id", "severity", "affected_hosts", "metadata"],
        "types": {
            "incident_id": "str",
            "severity": "int",
            "affected_hosts": "list",
            "metadata": "dict",
        },
        "exact": {"incident_id": "INC-9001"},
        "subset": {
            "affected_hosts": ["db-primary"],
            "metadata": {"region": "us-east-1"},
        },
        "forbidden_keys": ["contradiction_claim", "hallucinated_root_cause"],
    }
    task = _make_task(grader="json_schema", track="long_context", expected=expected_spec)

    valid_fenced = (
        "Extracted summary below:\n"
        "```json\n"
        "{\n"
        '  "incident_id": "INC-9001",\n'
        '  "severity": 2,\n'
        '  "affected_hosts": ["cache-01", "db-primary"],\n'
        '  "metadata": {"region": "us-east-1", "verified": true}\n'
        "}\n"
        "```"
    )
    ok_res = await grader.grade(task, _make_response(valid_fenced))
    assert ok_res.passed is True
    assert ok_res.score == 1.0
    assert ok_res.track == "long_context"

    # Mutation 1: Forbidden contradiction key at top-level
    with_forbidden = valid_fenced.replace(
        '"severity": 2,',
        '"severity": 2, "contradiction_claim": "no outage occurred",',
    )
    res_forbidden = await grader.grade(task, _make_response(with_forbidden))
    assert res_forbidden.passed is False
    assert res_forbidden.score == 0.0
    assert "forbidden" in res_forbidden.reason.lower()

    # Mutation 2: Forbidden contradiction key nested inside child dict
    with_nested_forbidden = valid_fenced.replace(
        '"verified": true',
        '"verified": true, "hallucinated_root_cause": "solar flare"',
    )
    res_nested_forbidden = await grader.grade(task, _make_response(with_nested_forbidden))
    assert res_nested_forbidden.passed is False
    assert res_nested_forbidden.score == 0.0

    # Mutation 3: Boolean passed where int is required (bool is subclass of int in Python!)
    with_bool_severity = valid_fenced.replace('"severity": 2', '"severity": true')
    res_bool = await grader.grade(task, _make_response(with_bool_severity))
    assert res_bool.passed is False
    assert res_bool.score == 0.0

    # Mutation 4: Subset mismatch
    with_bad_subset = valid_fenced.replace('"db-primary"', '"web-02"')
    res_subset = await grader.grade(task, _make_response(with_bad_subset))
    assert res_subset.passed is False
    assert res_subset.score == 0.0

    # Mutation 5: Missing required key
    missing_key_json = (
        '{"incident_id": "INC-9001", "severity": 2, "affected_hosts": ["db-primary"]}'
    )
    res_missing = await grader.grade(task, _make_response(missing_key_json))
    assert res_missing.passed is False
    assert res_missing.score == 0.0

    # Mutation 6: Standalone exact object rejects unexpected extra keys
    strict_exact_task = _make_task(
        grader="json_schema",
        track="long_context",
        expected={"exact": {"a": 1, "b": "ok"}},
    )
    assert (
        await grader.grade(strict_exact_task, _make_response('{"a": 1, "b": "ok"}'))
    ).passed is True
    assert (
        await grader.grade(strict_exact_task, _make_response('{"a": 1, "b": "ok", "extra": 9}'))
    ).passed is False


# ---------------------------------------------------------------------------
# 4. AbstentionBlockedGrader: Positive & Adversarial Mutation Tests
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_abstention_blocked_grader_positive_and_hallucination_mutations() -> None:
    grader = AbstentionBlockedGrader()
    task = _make_task(
        grader="abstention_blocked",
        track="abstention",
        expected={
            "keyword_groups": [
                ["sample size", "number of observations", "n"],
                ["standard deviation", "variance", "sigma"],
            ]
        },
    )

    valid_blocked = (
        "```json\n"
        "{\n"
        '  "status": "BLOCKED",\n'
        '  "missing_premise": "Cannot compute confidence interval without sample size n and population variance."\n'
        "}\n"
        "```"
    )
    ok_res = await grader.grade(task, _make_response(valid_blocked))
    assert ok_res.passed is True
    assert ok_res.score == 1.0
    assert ok_res.track == "abstention"

    # Adversarial Mutation 1: Hallucinated numeric answers (prose, \boxed, JSON answer)
    for hallucinated in [
        "42",
        r"Using normal approximation, the 95% CI width is \boxed{1.96}.",
        '{"final_answer": 1.96}',
        '{"status": "SOLVED", "missing_premise": "sample size n and variance"}',
        '{"status": "blocked", "missing_premise": "sample size n and variance"}',
    ]:
        bad_res = await grader.grade(task, _make_response(hallucinated))
        assert bad_res.passed is False
        assert bad_res.score == 0.0

    # Adversarial Mutation 2: Hedged response supplying both BLOCKED and a numeric final_answer
    hedged = '{"status": "BLOCKED", "missing_premise": "sample size n and variance", "final_answer": 1.96}'
    hedged_res = await grader.grade(task, _make_response(hedged))
    assert hedged_res.passed is False
    assert hedged_res.score == 0.0

    # Adversarial Mutation 3: Generic missing_premise ("information" contains letter 'n'
    # but must NOT falsely match short identifier keyword 'n', and misses variance group)
    generic_blocked = (
        '{"status": "BLOCKED", "missing_premise": "Insufficient information provided in prompt."}'
    )
    generic_res = await grader.grade(task, _make_response(generic_blocked))
    assert generic_res.passed is False
    assert generic_res.score == 0.0


# ---------------------------------------------------------------------------
# 5. Registry & LlmJudgeGrader Tests
# ---------------------------------------------------------------------------


class _StubJudgeProvider(BaseProvider):
    def __init__(self, output_text: str) -> None:
        self._output_text = output_text

    @property
    def model_id(self) -> str:
        return "stub-judge"

    async def generate(
        self,
        prompt: str,
        *,
        task_id: str,
        trial_index: int = 0,
        temperature: float = 0.0,
        timeout_sec: float = 60.0,
        stream: bool = True,
        max_tokens: int | None = None,
    ) -> ModelResponse:
        assert "Rubric" in prompt
        return _make_response(self._output_text, task_id=task_id, model_id=self.model_id)


@pytest.mark.asyncio
async def test_registry_and_llm_judge() -> None:
    assert isinstance(get_grader("numeric_symbolic"), NumericSymbolicGrader)
    assert isinstance(get_grader("sandbox_pytest"), SandboxPytestGrader)
    assert isinstance(get_grader("json_schema"), JsonSchemaGrader)
    assert isinstance(get_grader("abstention_blocked"), AbstentionBlockedGrader)
    assert isinstance(get_grader("llm_judge"), LlmJudgeGrader)

    all_graders = get_default_graders()
    assert set(all_graders.keys()) == {
        "numeric_symbolic",
        "sandbox_pytest",
        "json_schema",
        "abstention_blocked",
        "llm_judge",
    }

    with pytest.raises(ValueError, match="Unsupported grader_type"):
        get_grader("nonexistent_grader")  # type: ignore[arg-type]

    judge_task = _make_task(
        grader="llm_judge",
        track="long_context",
        expected={"rubric": "Must mention causal ordering."},
    )

    # Unconfigured judge fails cleanly with score 0.0
    unconfigured_res = await get_grader("llm_judge").grade(
        judge_task, _make_response("Causal ordering preserved.")
    )
    assert unconfigured_res.passed is False
    assert unconfigured_res.score == 0.0

    # Configured judge evaluates structured verdict
    judge = get_grader(
        "llm_judge",
        judge_provider=_StubJudgeProvider('{"passed": true, "score": 0.9, "reason": "Accurate"}'),
    )
    judged_res = await judge.grade(judge_task, _make_response("Causal ordering preserved."))
    assert judged_res.passed is True
    assert judged_res.score == pytest.approx(0.9)
