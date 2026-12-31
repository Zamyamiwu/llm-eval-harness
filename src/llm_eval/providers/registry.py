from __future__ import annotations

from llm_eval.interfaces import BaseProvider
from llm_eval.providers.config import ModelConfig
from llm_eval.providers.gemini import GeminiAdapter
from llm_eval.providers.openai_compat import OpenAICompatibleAdapter


def create_provider(cfg: ModelConfig) -> BaseProvider:
    """Instantiate the appropriate BaseProvider implementation from a ModelConfig."""
    if cfg.provider == "openai_compat":
        return OpenAICompatibleAdapter(cfg)
    if cfg.provider == "gemini":
        return GeminiAdapter(cfg)
    raise ValueError(f"Unsupported provider: {cfg.provider!r}")
