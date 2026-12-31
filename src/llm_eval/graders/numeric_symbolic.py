from __future__ import annotations

import ast
import math
import re
import time
from collections.abc import Callable
from fractions import Fraction
from typing import Final

from llm_eval.graders._extract import extract_json_candidates
from llm_eval.interfaces import BaseGrader
from llm_eval.models import EvalTask, GradeResult, GraderType, ModelResponse

MAX_EXPR_LENGTH: Final[int] = 256
MAX_AST_DEPTH: Final[int] = 12
MAX_EXPONENT: Final[int] = 1000
MAX_COMBINATORIAL_ARG: Final[int] = 1000
MAX_FRACTION_BITS: Final[int] = 2048
MAX_LOG10_MAGNITUDE: Final[float] = 305.0

_NumericValue = Fraction | float

_ANSWER_TAG_RE = re.compile(r"<answer>(.*?)</answer>", re.IGNORECASE | re.DOTALL)
_ANSWER_LINE_RE = re.compile(
    r"(?:^|\n)\s*(?:final\s+answer|answer)\s*[:=]\s*([^\n]+)\s*$",
    re.IGNORECASE,
)
_COMMA_NUMBER_RE = re.compile(r"^[+-]?\d{1,3}(?:,\d{3})+(?:\.\d+)?$")

_SAFE_CONSTANTS: Final[dict[str, float]] = {
    "pi": math.pi,
    "e": math.e,
    "tau": math.tau,
}


class _MathEvalError(ValueError):
    """Raised when extraction, security bounds, or AST evaluation fails."""


def _safe_factorial(x: float) -> float:
    if not float(x).is_integer() or x < 0 or x > MAX_COMBINATORIAL_ARG:
        raise _MathEvalError(
            f"factorial argument must be an integer in [0, {MAX_COMBINATORIAL_ARG}]"
        )
    return float(math.factorial(int(x)))


def _safe_comb(n: float, k: float) -> float:
    if (
        not float(n).is_integer()
        or not float(k).is_integer()
        or n < 0
        or k < 0
        or n > MAX_COMBINATORIAL_ARG
        or k > MAX_COMBINATORIAL_ARG
    ):
        raise _MathEvalError(f"comb arguments must be integers in [0, {MAX_COMBINATORIAL_ARG}]")
    return float(math.comb(int(n), int(k)))


def _safe_perm(n: float, k: float | None = None) -> float:
    if not float(n).is_integer() or n < 0 or n > MAX_COMBINATORIAL_ARG:
        raise _MathEvalError(f"perm n must be an integer in [0, {MAX_COMBINATORIAL_ARG}]")
    if k is None:
        return float(math.perm(int(n)))
    if not float(k).is_integer() or k < 0 or k > MAX_COMBINATORIAL_ARG:
        raise _MathEvalError(f"perm k must be an integer in [0, {MAX_COMBINATORIAL_ARG}]")
    return float(math.perm(int(n), int(k)))


def _safe_gcd(a: float, b: float) -> float:
    if not float(a).is_integer() or not float(b).is_integer():
        raise _MathEvalError("gcd arguments must be integers")
    return float(math.gcd(int(a), int(b)))


_UNARY_MATH_FUNCS: Final[dict[str, Callable[[float], float]]] = {
    "sqrt": math.sqrt,
    "sin": math.sin,
    "cos": math.cos,
    "tan": math.tan,
    "asin": math.asin,
    "acos": math.acos,
    "atan": math.atan,
    "sinh": math.sinh,
    "cosh": math.cosh,
    "tanh": math.tanh,
    "asinh": math.asinh,
    "acosh": math.acosh,
    "atanh": math.atanh,
    "exp": math.exp,
    "log2": math.log2,
    "log10": math.log10,
    "ln": math.log,
    "abs": abs,
    "fabs": math.fabs,
    "floor": lambda x: float(math.floor(x)),
    "ceil": lambda x: float(math.ceil(x)),
    "degrees": math.degrees,
    "radians": math.radians,
    "erf": math.erf,
    "erfc": math.erfc,
    "gamma": math.gamma,
    "lgamma": math.lgamma,
    "factorial": _safe_factorial,
}

_BINARY_MATH_FUNCS: Final[dict[str, Callable[[float, float], float]]] = {
    "atan2": math.atan2,
    "hypot": math.hypot,
    "comb": _safe_comb,
    "gcd": _safe_gcd,
}


def _extract_brace_group(text: str, open_brace_idx: int) -> tuple[str, int] | None:
    if open_brace_idx >= len(text) or text[open_brace_idx] != "{":
        return None
    depth = 0
    idx = open_brace_idx
    while idx < len(text):
        ch = text[idx]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return text[open_brace_idx + 1 : idx], idx + 1
        idx += 1
    return None


def _extract_last_boxed(text: str) -> str | None:
    marker = "\\boxed"
    search_from = 0
    last_content: str | None = None
    while True:
        pos = text.find(marker, search_from)
        if pos == -1:
            break
        brace_pos = pos + len(marker)
        while brace_pos < len(text) and text[brace_pos].isspace():
            brace_pos += 1
        extracted = _extract_brace_group(text, brace_pos)
        if extracted is not None:
            last_content, next_pos = extracted
            search_from = next_pos
        else:
            search_from = pos + len(marker)
    return last_content


def _replace_latex_frac_and_sqrt(expr: str) -> str:
    # Replace \frac{a}{b}, \dfrac{a}{b}, \tfrac{a}{b} and \sqrt{a} safely.
    for cmd in ("\\dfrac", "\\tfrac", "\\frac"):
        while cmd in expr:
            idx = expr.find(cmd)
            cursor = idx + len(cmd)
            while cursor < len(expr) and expr[cursor].isspace():
                cursor += 1
            num_group = _extract_brace_group(expr, cursor)
            if num_group is None:
                break
            num_text, cursor = num_group
            while cursor < len(expr) and expr[cursor].isspace():
                cursor += 1
            den_group = _extract_brace_group(expr, cursor)
            if den_group is None:
                break
            den_text, cursor = den_group
            expr = f"{expr[:idx]}(({num_text})/({den_text})){expr[cursor:]}"
            if len(expr) > MAX_EXPR_LENGTH:
                raise _MathEvalError(
                    f"Normalized expression exceeds maximum length of {MAX_EXPR_LENGTH} characters"
                )

    while "\\sqrt" in expr:
        idx = expr.find("\\sqrt")
        cursor = idx + len("\\sqrt")
        while cursor < len(expr) and expr[cursor].isspace():
            cursor += 1
        arg_group = _extract_brace_group(expr, cursor)
        if arg_group is None:
            break
        arg_text, cursor = arg_group
        expr = f"{expr[:idx]}sqrt({arg_text}){expr[cursor:]}"
        if len(expr) > MAX_EXPR_LENGTH:
            raise _MathEvalError(
                f"Normalized expression exceeds maximum length of {MAX_EXPR_LENGTH} characters"
            )

    return expr


def _normalize_expression(raw_expr: str) -> str:
    expr = raw_expr.strip()
    if not expr:
        raise _MathEvalError("Empty mathematical expression")
    if len(expr) > MAX_EXPR_LENGTH:
        raise _MathEvalError(f"Expression length {len(expr)} exceeds cap of {MAX_EXPR_LENGTH}")

    # Unwrap nested \boxed{...} if JSON final_answer contained LaTeX \boxed{...}
    boxed = _extract_last_boxed(expr)
    if boxed is not None:
        expr = boxed.strip()

    if expr.startswith("$$") and expr.endswith("$$") and len(expr) >= 4:
        expr = expr[2:-2].strip()
    elif expr.startswith("$") and expr.endswith("$") and len(expr) >= 2:
        expr = expr[1:-1].strip()

    expr = expr.replace("\u2212", "-")
    expr = (
        expr.replace("\\left(", "(")
        .replace("\\right)", ")")
        .replace("\\cdot", "*")
        .replace("\\times", "*")
        .replace("\\div", "/")
        .replace("\\pi", "pi")
    )
    expr = _replace_latex_frac_and_sqrt(expr)

    if _COMMA_NUMBER_RE.fullmatch(expr):
        expr = expr.replace(",", "")

    expr = expr.strip()
    if not expr:
        raise _MathEvalError("Empty mathematical expression after normalization")
    if len(expr) > MAX_EXPR_LENGTH:
        raise _MathEvalError(f"Expression length {len(expr)} exceeds cap of {MAX_EXPR_LENGTH}")
    return expr


def extract_candidate_answer(raw_text: str) -> str:
    """Extract candidate math expression from JSON, \\boxed{}, <answer>, or bare single-line output."""
    if not raw_text or not raw_text.strip():
        raise _MathEvalError("Empty model response")

    json_candidates = extract_json_candidates(raw_text)
    for item in reversed(json_candidates):
        if isinstance(item, dict):
            for key in ("final_answer", "answer"):
                if key in item:
                    val = item[key]
                    if isinstance(val, bool) or val is None or isinstance(val, (list, dict)):
                        raise _MathEvalError(f"Invalid type for JSON '{key}': {type(val).__name__}")
                    if isinstance(val, (int, float)):
                        if not math.isfinite(val):
                            raise _MathEvalError("Non-finite numeric value in JSON answer")
                        return repr(val)
                    if isinstance(val, str):
                        return val
                    raise _MathEvalError(f"Unsupported value in JSON '{key}'")

    boxed = _extract_last_boxed(raw_text)
    if boxed is not None:
        return boxed

    tag_matches = _ANSWER_TAG_RE.findall(raw_text)
    if tag_matches:
        return str(tag_matches[-1])

    line_match = _ANSWER_LINE_RE.search(raw_text.strip())
    if line_match is not None:
        return line_match.group(1)

    stripped = raw_text.strip()
    if "\n" not in stripped and "\r" not in stripped:
        return stripped

    raise _MathEvalError(
        "Could not extract final answer (expected JSON {'final_answer': ...}, \\boxed{...}, or <answer>...</answer>)"
    )


def _compute_expr_depth(root: ast.AST) -> int:
    """Compute maximum expression nesting depth iteratively without hitting Python recursion limits."""
    max_depth = 0
    stack: list[tuple[ast.AST, int]] = [(root, 1)]
    while stack:
        node, depth = stack.pop()
        max_depth = max(max_depth, depth)
        if depth > MAX_AST_DEPTH:
            return depth
        for child in ast.iter_child_nodes(node):
            if isinstance(child, ast.expr):
                stack.append((child, depth + 1))
            elif not isinstance(child, (ast.expr_context, ast.operator, ast.unaryop)):
                # Disallowed non-expr structural AST nodes (comprehensions, arguments, keywords, etc.)
                stack.append((child, depth + 1))
    return max_depth


def _fraction_within_bounds(frac: Fraction) -> bool:
    return (
        frac.numerator.bit_length() <= MAX_FRACTION_BITS
        and frac.denominator.bit_length() <= MAX_FRACTION_BITS
    )


def _to_float(val: _NumericValue) -> float:
    try:
        result = float(val)
    except OverflowError as exc:
        raise _MathEvalError("Numeric overflow during float conversion") from exc
    if not math.isfinite(result):
        raise _MathEvalError("Expression evaluated to non-finite float")
    return result


def _eval_pow(left: _NumericValue, right: _NumericValue) -> _NumericValue:
    exp_float = _to_float(right)
    if abs(exp_float) > MAX_EXPONENT:
        raise _MathEvalError(f"Exponent {exp_float:g} exceeds cap of {MAX_EXPONENT}")

    base_float = _to_float(left)
    if base_float == 0.0 and exp_float < 0.0:
        raise _MathEvalError("Zero cannot be raised to a negative power")
    if base_float < 0.0 and not exp_float.is_integer():
        raise _MathEvalError("Negative base with fractional exponent is not real-valued")

    if (
        abs(base_float) > 1.0
        and exp_float > 0.0
        and exp_float * math.log10(abs(base_float)) > MAX_LOG10_MAGNITUDE
    ):
        raise _MathEvalError("Exponentiation magnitude exceeds safe float limit")
    if (
        0.0 < abs(base_float) < 1.0
        and exp_float < 0.0
        and (-exp_float) * (-math.log10(abs(base_float))) > MAX_LOG10_MAGNITUDE
    ):
        raise _MathEvalError("Exponentiation magnitude exceeds safe float limit")

    if isinstance(left, Fraction) and isinstance(right, Fraction) and right.denominator == 1:
        exp_int = int(right.numerator)
        est_bits = max(left.numerator.bit_length(), left.denominator.bit_length(), 1) * max(
            abs(exp_int), 1
        )
        if est_bits <= MAX_FRACTION_BITS:
            frac_res = left**exp_int
            if _fraction_within_bounds(frac_res):
                return frac_res

    try:
        powered = math.pow(base_float, exp_float)
    except (ValueError, OverflowError) as exc:
        raise _MathEvalError(f"Invalid power operation: {exc}") from exc
    if not math.isfinite(powered):
        raise _MathEvalError("Power operation produced non-finite result")
    return powered


def _eval_ast_node(node: ast.AST) -> _NumericValue:
    if isinstance(node, ast.Constant):
        val = node.value
        if isinstance(val, bool) or not isinstance(val, (int, float)):
            raise _MathEvalError(f"Disallowed literal constant type: {type(val).__name__}")
        if not math.isfinite(val):
            raise _MathEvalError("Non-finite numeric literal")
        if isinstance(val, int):
            if val.bit_length() <= MAX_FRACTION_BITS:
                return Fraction(val)
            return _to_float(float(val))
        return val

    if isinstance(node, ast.UnaryOp):
        operand = _eval_ast_node(node.operand)
        if isinstance(node.op, ast.USub):
            return -operand
        if isinstance(node.op, ast.UAdd):
            return +operand
        raise _MathEvalError(f"Disallowed unary operator: {type(node.op).__name__}")

    if isinstance(node, ast.BinOp):
        left = _eval_ast_node(node.left)
        right = _eval_ast_node(node.right)

        if isinstance(node.op, ast.Pow):
            return _eval_pow(left, right)

        if isinstance(left, Fraction) and isinstance(right, Fraction):
            if isinstance(node.op, ast.Add):
                res_frac = left + right
            elif isinstance(node.op, ast.Sub):
                res_frac = left - right
            elif isinstance(node.op, ast.Mult):
                res_frac = left * right
            elif isinstance(node.op, ast.Div):
                if right == 0:
                    raise _MathEvalError("Division by zero")
                res_frac = left / right
            else:
                raise _MathEvalError(f"Disallowed binary operator: {type(node.op).__name__}")

            if _fraction_within_bounds(res_frac):
                return res_frac
            return _to_float(res_frac)

        lf = _to_float(left)
        rf = _to_float(right)
        if isinstance(node.op, ast.Add):
            res = lf + rf
        elif isinstance(node.op, ast.Sub):
            res = lf - rf
        elif isinstance(node.op, ast.Mult):
            res = lf * rf
        elif isinstance(node.op, ast.Div):
            if rf == 0.0:
                raise _MathEvalError("Division by zero")
            res = lf / rf
        else:
            raise _MathEvalError(f"Disallowed binary operator: {type(node.op).__name__}")

        if not math.isfinite(res):
            raise _MathEvalError("Binary operation produced non-finite value")
        return res

    if isinstance(node, ast.Name):
        if node.id in _SAFE_CONSTANTS:
            return _SAFE_CONSTANTS[node.id]
        raise _MathEvalError(f"Disallowed identifier: {node.id!r}")

    if isinstance(node, ast.Attribute):
        if (
            isinstance(node.value, ast.Name)
            and node.value.id == "math"
            and node.attr in _SAFE_CONSTANTS
        ):
            return _SAFE_CONSTANTS[node.attr]
        raise _MathEvalError("Disallowed attribute access in math expression")

    if isinstance(node, ast.Call):
        if node.keywords:
            raise _MathEvalError("Keyword arguments are not permitted in math expressions")

        if isinstance(node.func, ast.Name):
            func_name = node.func.id
        elif (
            isinstance(node.func, ast.Attribute)
            and isinstance(node.func.value, ast.Name)
            and node.func.value.id == "math"
        ):
            func_name = node.func.attr
        else:
            raise _MathEvalError("Disallowed callable target in math expression")

        eval_args = [_to_float(_eval_ast_node(arg)) for arg in node.args]

        try:
            if func_name == "log":
                if len(eval_args) == 1:
                    out = math.log(eval_args[0])
                elif len(eval_args) == 2:
                    out = math.log(eval_args[0], eval_args[1])
                else:
                    raise _MathEvalError("log() expects 1 or 2 arguments")
            elif func_name == "perm":
                if len(eval_args) == 1:
                    out = _safe_perm(eval_args[0])
                elif len(eval_args) == 2:
                    out = _safe_perm(eval_args[0], eval_args[1])
                else:
                    raise _MathEvalError("perm() expects 1 or 2 arguments")
            elif func_name in _UNARY_MATH_FUNCS:
                if len(eval_args) != 1:
                    raise _MathEvalError(f"{func_name}() expects exactly 1 argument")
                out = _UNARY_MATH_FUNCS[func_name](eval_args[0])
            elif func_name in _BINARY_MATH_FUNCS:
                if len(eval_args) != 2:
                    raise _MathEvalError(f"{func_name}() expects exactly 2 arguments")
                out = _BINARY_MATH_FUNCS[func_name](eval_args[0], eval_args[1])
            else:
                raise _MathEvalError(f"Disallowed function call: {func_name!r}")
        except _MathEvalError:
            raise
        except (ValueError, ZeroDivisionError, OverflowError) as exc:
            raise _MathEvalError(f"Math domain/overflow error in {func_name}(): {exc}") from exc

        if not math.isfinite(out):
            raise _MathEvalError(f"{func_name}() produced non-finite value")
        return out

    raise _MathEvalError(f"Disallowed AST construct: {type(node).__name__}")


def evaluate_safe_math(raw_expr: str) -> _NumericValue:
    """Safely parse and evaluate a bounded mathematical expression via AST whitelist."""
    normalized = _normalize_expression(raw_expr)
    try:
        parsed = ast.parse(normalized, mode="eval")
    except (SyntaxError, ValueError, RecursionError, MemoryError) as exc:
        raise _MathEvalError(f"Invalid math syntax: {exc}") from exc

    depth = _compute_expr_depth(parsed.body)
    if depth > MAX_AST_DEPTH:
        raise _MathEvalError(f"AST depth {depth} exceeds maximum cap of {MAX_AST_DEPTH}")

    return _eval_ast_node(parsed.body)


def _resolve_expected_value(expected_dict: dict[str, object]) -> _NumericValue:
    for key in ("answer", "final_answer", "value", "target"):
        if key in expected_dict:
            raw_target = expected_dict[key]
            if isinstance(raw_target, bool):
                raise _MathEvalError(f"Expected '{key}' cannot be boolean")
            if isinstance(raw_target, int):
                return Fraction(raw_target)
            if isinstance(raw_target, float):
                if not math.isfinite(raw_target):
                    raise _MathEvalError("Expected float target must be finite")
                return raw_target
            if isinstance(raw_target, str):
                return evaluate_safe_math(raw_target)
            raise _MathEvalError(
                f"Unsupported type for expected '{key}': {type(raw_target).__name__}"
            )
    raise _MathEvalError(
        "task.expected must define one of: 'answer', 'final_answer', 'value', 'target'"
    )


def _read_tolerance(expected_dict: dict[str, object], key: str, default: float) -> float:
    raw = expected_dict.get(key, default)
    if isinstance(raw, bool) or not isinstance(raw, (int, float)):
        raise _MathEvalError(f"Invalid tolerance '{key}': expected numeric value")
    tol = float(raw)
    if not math.isfinite(tol) or tol < 0.0:
        raise _MathEvalError(f"Invalid tolerance '{key}': must be non-negative finite number")
    return tol


class NumericSymbolicGrader(BaseGrader):
    """Deterministic AST-whitelisted numeric and rational/safe-math grader."""

    @property
    def grader_type(self) -> GraderType:
        return "numeric_symbolic"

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

        try:
            expected_val = _resolve_expected_value(task.expected)
            rel_tol = _read_tolerance(task.expected, "rel_tol", 1e-6)
            abs_tol = _read_tolerance(task.expected, "abs_tol", 1e-9)

            candidate_expr = extract_candidate_answer(response.raw_text)
            actual_val = evaluate_safe_math(candidate_expr)

            if (
                isinstance(actual_val, Fraction)
                and isinstance(expected_val, Fraction)
                and actual_val == expected_val
            ):
                passed = True
            else:
                passed = math.isclose(
                    _to_float(actual_val),
                    _to_float(expected_val),
                    rel_tol=rel_tol,
                    abs_tol=abs_tol,
                )

            if passed:
                reason = f"Matched expected value ({_to_float(actual_val):.12g})"
            else:
                reason = (
                    f"Value mismatch: got {_to_float(actual_val):.12g}, "
                    f"expected {_to_float(expected_val):.12g} "
                    f"(rel_tol={rel_tol:g}, abs_tol={abs_tol:g})"
                )
        except _MathEvalError as exc:
            passed = False
            reason = f"Math evaluation rejected: {exc}"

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
