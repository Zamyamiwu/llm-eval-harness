from __future__ import annotations

from llm_eval.graders.abstention import AbstentionBlockedGrader
from llm_eval.graders.json_schema import JsonSchemaGrader
from llm_eval.graders.llm_judge import LlmJudgeGrader
from llm_eval.graders.numeric_symbolic import NumericSymbolicGrader
from llm_eval.graders.sandbox_pytest import SandboxPytestGrader
from llm_eval.interfaces import BaseGrader, BaseProvider
from llm_eval.models import GraderType


def get_grader(
    grader_type: GraderType,
    *,
    judge_provider: BaseProvider | None = None,
) -> BaseGrader:
    """Instantiate a BaseGrader for the requested canonical GraderType."""
    if grader_type == "numeric_symbolic":
        return NumericSymbolicGrader()
    if grader_type == "sandbox_pytest":
        return SandboxPytestGrader()
    if grader_type == "json_schema":
        return JsonSchemaGrader()
    if grader_type == "abstention_blocked":
        return AbstentionBlockedGrader()
    if grader_type == "llm_judge":
        return LlmJudgeGrader(provider=judge_provider)
    raise ValueError(f"Unsupported grader_type: {grader_type!r}")


def get_default_graders(
    *,
    judge_provider: BaseProvider | None = None,
) -> dict[GraderType, BaseGrader]:
    """Return a full GraderType -> BaseGrader mapping suitable for RunnerProtocol."""
    return {
        "numeric_symbolic": NumericSymbolicGrader(),
        "sandbox_pytest": SandboxPytestGrader(),
        "json_schema": JsonSchemaGrader(),
        "abstention_blocked": AbstentionBlockedGrader(),
        "llm_judge": LlmJudgeGrader(provider=judge_provider),
    }
