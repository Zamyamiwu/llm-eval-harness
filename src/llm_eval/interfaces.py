from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
from typing import Protocol

from llm_eval.models import (
    EvalTask,
    GradeResult,
    GraderType,
    ModelResponse,
    RunSummary,
    TrialRecord,
)


class BaseProvider(ABC):
    @property
    @abstractmethod
    def model_id(self) -> str:
        pass

    @abstractmethod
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
        pass


class BaseGrader(ABC):
    @property
    @abstractmethod
    def grader_type(self) -> GraderType:
        pass

    @abstractmethod
    async def grade(self, task: EvalTask, response: ModelResponse) -> GradeResult:
        pass


class RunStoreProtocol(Protocol):
    async def init_db(self) -> None: ...

    async def close(self) -> None: ...

    async def save_run(self, summary: RunSummary) -> None: ...

    async def save_trial(
        self,
        run_id: str,
        response: ModelResponse,
        grade: GradeResult,
        *,
        repair_attempted: bool = False,
        repair_passed: bool | None = None,
        repair_latency_ms: float | None = None,
        repair_cost_usd: float = 0.0,
        repair_failure_reason: str | None = None,
    ) -> None: ...

    async def get_run(self, run_id: str) -> RunSummary | None: ...

    async def list_runs(self, *, limit: int = 50) -> list[RunSummary]: ...

    async def get_trials(self, run_id: str) -> list[TrialRecord]: ...


class RunnerProtocol(Protocol):
    async def run_suite(
        self,
        *,
        tasks: Sequence[EvalTask],
        providers: Sequence[BaseProvider],
        graders: Mapping[GraderType, BaseGrader],
        store: RunStoreProtocol,
        trials_per_task: int = 1,
        temperature: float = 0.0,
        suite_name: str = "",
        max_concurrency: int = 8,
    ) -> RunSummary: ...
