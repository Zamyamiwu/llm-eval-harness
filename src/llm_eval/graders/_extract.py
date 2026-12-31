from __future__ import annotations

import json
import re
from typing import Any

_FENCED_BLOCK_RE = re.compile(
    r"```(?P<lang>[A-Za-z0-9_+-]*)[ \t]*\r?\n(?P<body>.*?)```",
    re.DOTALL,
)


def _reject_non_finite(token: str) -> Any:
    raise ValueError(f"Non-standard JSON constant rejected: {token}")


def extract_fenced_blocks(text: str, *, languages: tuple[str, ...] | None = None) -> list[str]:
    """Return fenced markdown block bodies, optionally filtered by language tag."""
    allowed = {lang.lower() for lang in languages} if languages is not None else None
    results: list[str] = []
    for match in _FENCED_BLOCK_RE.finditer(text):
        lang = match.group("lang").strip().lower()
        if allowed is None or lang in allowed:
            results.append(match.group("body"))
    return results


def extract_json_candidates(text: str) -> list[Any]:
    """Extract valid JSON values from fenced blocks or top-level JSON spans."""
    candidates: list[Any] = []

    fenced_json = extract_fenced_blocks(text, languages=("json", "jsonc", ""))
    for block in fenced_json:
        stripped_block = block.strip()
        if not stripped_block:
            continue
        try:
            candidates.append(json.loads(stripped_block, parse_constant=_reject_non_finite))
        except ValueError:
            continue

    if candidates:
        return candidates

    stripped = text.strip()
    if not stripped:
        return []

    try:
        return [json.loads(stripped, parse_constant=_reject_non_finite)]
    except ValueError:
        pass

    decoder = json.JSONDecoder(parse_constant=_reject_non_finite)
    idx = 0
    length = len(text)
    while idx < length:
        ch = text[idx]
        if ch in "{[":
            try:
                obj, end_idx = decoder.raw_decode(text, idx)
            except ValueError:
                idx += 1
                continue
            candidates.append(obj)
            idx = end_idx
        else:
            idx += 1

    return candidates


def extract_json_value(text: str) -> Any:
    """Extract the final top-level JSON value from model output, or raise ValueError."""
    candidates = extract_json_candidates(text)
    if not candidates:
        raise ValueError("No valid JSON payload found in response")
    return candidates[-1]


def extract_json_object(text: str) -> dict[str, Any]:
    """Extract the final top-level JSON object (dict) from model output."""
    candidates = extract_json_candidates(text)
    dict_candidates = [item for item in candidates if isinstance(item, dict)]
    if not dict_candidates:
        if candidates:
            actual_type = type(candidates[-1]).__name__
            raise ValueError(f"Expected JSON object, got {actual_type}")
        raise ValueError("No valid JSON object found in response")
    return dict_candidates[-1]
