from __future__ import annotations

import re
from datetime import UTC, datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

TrackType = Literal["math_stats", "systems_code", "long_context", "abstention"]
GraderType = Literal[
    "numeric_symbolic",
    "sandbox_pytest",
    "json_schema",
    "abstention_blocked",
    "llm_judge",
]
MetricKey = Literal[
    "pass_at_1",
    "pass_pow_k",
    "mean_score",
    "error_rate",
    "ttft_p50_ms",
    "ttft_p95_ms",
    "latency_p50_ms",
    "latency_p95_ms",
    "avg_tokens_per_sec",
    "total_usd_cost",
    "total_input_tokens",
    "total_billable_output_tokens",
    "total_reasoning_tokens",
]
CANONICAL_METRIC_KEYS: tuple[MetricKey, ...] = (
    "pass_at_1",
    "pass_pow_k",
    "mean_score",
    "error_rate",
    "ttft_p50_ms",
    "ttft_p95_ms",
    "latency_p50_ms",
    "latency_p95_ms",
    "avg_tokens_per_sec",
    "total_usd_cost",
    "total_input_tokens",
    "total_billable_output_tokens",
    "total_reasoning_tokens",
)

_SECRET_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"(?i)(bearer\s+)[A-Za-z0-9._~+/=-]{8,}"), r"\1[REDACTED]"),
    (
        re.compile(r"(?i)((?:authorization|x-api-key|x-goog-api-key|api-key)\s*[:=]\s*)[^\s,;\"']+"),
        r"\1[REDACTED]",
    ),
    (
        re.compile(r"(?i)([?&](?:key|api_key|apikey|token|access_token|secret)=)[^&\s\"'#]+"),
        r"\1[REDACTED]",
    ),
    (re.compile(r"\bAIza[0-9A-Za-z_-]{20,}\b"), "[REDACTED_API_KEY]"),
    (re.compile(r"\bsk-(?:proj-|or-v1-|ant-api\d*-)?[0-9A-Za-z_-]{16,}\b"), "[REDACTED_API_KEY]"),
)


def redact_secrets(text: str) -> str:
    """Scrub API keys, bearer tokens, and auth query parameters from persisted text."""
    scrubbed = text
    for pattern, replacement in _SECRET_PATTERNS:
        scrubbed = pattern.sub(replacement, scrubbed)
    return scrubbed


class EvalTask(BaseModel):
    model_config = ConfigDict(extra="forbid")

    task_id: str
    track: TrackType
    grader: GraderType
    prompt: str
    expected: dict[str, Any]
    reference_solution: str
    timeout_sec: float = Field(default=30.0, gt=0)
    metadata: dict[str, Any] = Field(default_factory=dict)


class TokenUsage(BaseModel):
    model_config = ConfigDict(extra="forbid")

    input_tokens: int = Field(ge=0)
    cached_input_tokens: int = Field(default=0, ge=0)
    output_tokens: int = Field(ge=0)
    reasoning_tokens: int = Field(default=0, ge=0)
    reasoning_included_in_output: bool = False

    @model_validator(mode="after")
    def _validate_token_invariants(self) -> TokenUsage:
        if self.cached_input_tokens > self.input_tokens:
            raise ValueError("cached_input_tokens cannot exceed input_tokens")
        if self.reasoning_included_in_output and self.reasoning_tokens > self.output_tokens:
            raise ValueError(
                "reasoning_tokens cannot exceed output_tokens when reasoning_included_in_output is True"
            )
        return self

    @property
    def visible_output_tokens(self) -> int:
        if self.reasoning_included_in_output:
            return self.output_tokens - self.reasoning_tokens
        return self.output_tokens

    @property
    def billable_output_tokens(self) -> int:
        if self.reasoning_included_in_output:
            return self.output_tokens
        return self.output_tokens + self.reasoning_tokens

    @property
    def total_tokens(self) -> int:
        return self.input_tokens + self.billable_output_tokens


class ModelResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    task_id: str
    model_id: str
    trial_index: int = Field(ge=0)
    raw_text: str
    streamed: bool = False
    ttft_ms: float | None = Field(default=None, ge=0)
    total_latency_ms: float = Field(ge=0)
    tokens_per_sec: float | None = Field(default=None, ge=0)
    usage: TokenUsage
    estimated_usd_cost: float = Field(ge=0.0)
    error: str | None = None
    timestamp_utc: datetime = Field(default_factory=lambda: datetime.now(UTC))

    @field_validator("error")
    @classmethod
    def _scrub_error(cls, value: str | None) -> str | None:
        return redact_secrets(value) if value is not None else None

    @model_validator(mode="after")
    def _validate_latency_invariants(self) -> ModelResponse:
        if self.ttft_ms is not None and self.ttft_ms > self.total_latency_ms:
            raise ValueError("ttft_ms cannot exceed total_latency_ms")
        return self


class GradeResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    task_id: str
    model_id: str
    trial_index: int = Field(ge=0)
    track: TrackType | None = None
    passed: bool
    score: float = Field(ge=0.0, le=1.0)
    grader_type: GraderType
    reason: str
    execution_ms: float = Field(ge=0.0)

    @field_validator("reason")
    @classmethod
    def _scrub_reason(cls, value: str) -> str:
        return redact_secrets(value)


class TrialRecord(BaseModel):
    model_config = ConfigDict(extra="forbid")

    run_id: str
    track: TrackType | None = None
    response: ModelResponse
    grade: GradeResult
    repair_attempted: bool = False
    repair_passed: bool | None = None
    repair_latency_ms: float | None = Field(default=None, ge=0.0)
    repair_cost_usd: float = Field(default=0.0, ge=0.0)
    repair_failure_reason: str | None = None

    @field_validator("repair_failure_reason")
    @classmethod
    def _scrub_repair_failure_reason(cls, value: str | None) -> str | None:
        return redact_secrets(value) if value is not None else None

    @model_validator(mode="after")
    def _validate_alignment(self) -> TrialRecord:
        if (
            self.response.task_id != self.grade.task_id
            or self.response.model_id != self.grade.model_id
            or self.response.trial_index != self.grade.trial_index
        ):
            raise ValueError("ModelResponse and GradeResult task/model/trial keys must match")
        if self.track is None and self.grade.track is not None:
            self.track = self.grade.track
        return self


class RunSummary(BaseModel):
    model_config = ConfigDict(extra="forbid")

    run_id: str
    git_commit: str
    suite_name: str = ""
    suite_hash: str
    created_at_utc: datetime = Field(default_factory=lambda: datetime.now(UTC))
    models: list[str]
    task_count: int = Field(default=0, ge=0)
    trials_per_task: int = Field(ge=1)
    temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    metrics_by_model: dict[str, dict[str, float]]
    metrics_by_track: dict[str, dict[TrackType, dict[str, float]]] = Field(default_factory=dict)
