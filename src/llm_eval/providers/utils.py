from __future__ import annotations

import asyncio
import random
import re
from collections.abc import Awaitable, Callable

from llm_eval.models import TokenUsage, redact_secrets
from llm_eval.providers.config import ModelConfig

_EXTRA_SECRET_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"(?i)(https?://)[^/\s:@]+:[^/\s@]+@"), r"\1[REDACTED]@"),
    (
        re.compile(
            r"(?i)((?:authorization|x-api-key|x-goog-api-key|api-key)\s*[:=]\s*)"
            r"(?:bearer\s+)?(?!\[REDACTED)[^\s,;\"')]+"
        ),
        r"\1[REDACTED]",
    ),
    (
        re.compile(r"(?i)(bearer\s+)(?!\[REDACTED)[^\s,;\"')]+"),
        r"\1[REDACTED]",
    ),
    (
        re.compile(
            r"(?i)((?:[?&]|\b)(?:key|api_key|apikey|token|access_token|secret)=)"
            r"(?!\[REDACTED)[^&\s,;\"')#]+"
        ),
        r"\1[REDACTED]",
    ),
    (re.compile(r"\bAIza[0-9A-Za-z_-]{6,}\b"), "[REDACTED_API_KEY]"),
    (re.compile(r"\bsk-(?:proj-|or-v1-|ant-api\d*-)?[0-9A-Za-z_-]{6,}\b"), "[REDACTED_API_KEY]"),
)


def scrub_secrets(text: str) -> str:
    """Scrub bearer tokens, sk-/AIza keys, auth headers, and key=... params from text."""
    scrubbed = text
    for pattern, replacement in _EXTRA_SECRET_PATTERNS:
        scrubbed = pattern.sub(replacement, scrubbed)
    return redact_secrets(scrubbed)


def compute_cost_usd(usage: TokenUsage, cfg: ModelConfig) -> float:
    """Compute estimated USD cost while preventing double-billing of reasoning tokens."""
    included = usage.reasoning_included_in_output or cfg.reasoning_included_in_output
    if included:
        if usage.reasoning_tokens > usage.output_tokens:
            raise ValueError(
                "reasoning_tokens cannot exceed output_tokens when reasoning_included_in_output is True"
            )
        visible_output_tokens = usage.output_tokens - usage.reasoning_tokens
    else:
        visible_output_tokens = usage.output_tokens

    reasoning_rate = (
        cfg.reasoning_cost_per_1m if cfg.reasoning_cost_per_1m > 0.0 else cfg.output_cost_per_1m
    )

    input_cost = (usage.input_tokens / 1_000_000.0) * cfg.input_cost_per_1m
    visible_output_cost = (visible_output_tokens / 1_000_000.0) * cfg.output_cost_per_1m
    reasoning_cost = (usage.reasoning_tokens / 1_000_000.0) * reasoning_rate
    return input_cost + visible_output_cost + reasoning_cost


def is_retryable_status(status_code: int) -> bool:
    """Return True only for rate-limit (429) and transient server (5xx) HTTP statuses."""
    return status_code == 429 or 500 <= status_code <= 599


def compute_backoff_sec(
    attempt: int,
    *,
    base_delay_sec: float = 0.5,
    max_delay_sec: float = 8.0,
) -> float:
    """Compute exponential backoff delay with jitter in [0.5 * cap, 1.0 * cap]."""
    capped = min(max_delay_sec, base_delay_sec * (2**attempt))
    jitter_factor = random.uniform(0.5, 1.0)
    return capped * jitter_factor


class ProviderCallError(Exception):
    """Internal provider call exception carrying retryability and scrubbed message."""

    def __init__(
        self,
        message: str,
        *,
        retryable: bool,
        status_code: int | None = None,
    ) -> None:
        scrubbed = scrub_secrets(message)
        super().__init__(scrubbed)
        self.scrubbed_message = scrubbed
        self.retryable = retryable
        self.status_code = status_code


async def execute_with_retry[T](
    operation: Callable[[], Awaitable[T]],
    *,
    max_retries: int = 3,
    base_delay_sec: float = 0.5,
    max_delay_sec: float = 8.0,
) -> T:
    """Execute an async provider operation with exponential backoff + jitter on retryable errors."""
    attempt = 0
    while True:
        try:
            return await operation()
        except ProviderCallError as exc:
            if not exc.retryable or attempt >= max_retries:
                raise
            delay = compute_backoff_sec(
                attempt,
                base_delay_sec=base_delay_sec,
                max_delay_sec=max_delay_sec,
            )
            attempt += 1
            await asyncio.sleep(delay)
