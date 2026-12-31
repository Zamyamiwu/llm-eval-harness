from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any, Literal
from urllib.parse import urlparse

import yaml
from pydantic import BaseModel, ConfigDict, Field, SecretStr, field_validator, model_validator

ProviderType = Literal["openai_compat", "gemini"]

_ENV_VAR_NAME_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_SECRET_QUERY_KEY_RE = re.compile(r"(?i)(?:^|&)(?:key|api_key|apikey|token|access_token|secret)=")


class ModelConfig(BaseModel):
    """Validated configuration for an LLM provider endpoint."""

    model_config = ConfigDict(extra="forbid")

    model_id: str = Field(min_length=1)
    provider: ProviderType
    model_name: str = Field(min_length=1)
    base_url: str | None = None
    api_key_env: str | None = None
    input_cost_per_1m: float = Field(default=0.0, ge=0.0)
    output_cost_per_1m: float = Field(default=0.0, ge=0.0)
    reasoning_cost_per_1m: float = Field(default=0.0, ge=0.0)
    reasoning_included_in_output: bool = False
    max_concurrency: int = Field(default=4, ge=1)

    @field_validator("base_url")
    @classmethod
    def _validate_base_url(cls, value: str | None) -> str | None:
        if value is None:
            return None
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("base_url cannot be empty when provided")
        raw_scheme = cleaned.split(":", 1)[0]
        parsed = urlparse(cleaned)
        if raw_scheme not in ("http", "https") or parsed.scheme not in ("http", "https"):
            raise ValueError("base_url scheme must be strictly 'http' or 'https'")
        if not parsed.netloc or parsed.hostname is None:
            raise ValueError("base_url must include a valid host")
        if parsed.username is not None or parsed.password is not None:
            raise ValueError("base_url must not contain embedded credentials")
        if parsed.query and _SECRET_QUERY_KEY_RE.search(parsed.query):
            raise ValueError("base_url must not contain API keys or tokens in query parameters")
        return cleaned.rstrip("/")

    @field_validator("api_key_env")
    @classmethod
    def _validate_api_key_env(cls, value: str | None) -> str | None:
        if value is None:
            return None
        cleaned = value.strip()
        if not cleaned:
            return None
        if cleaned.startswith("AIza") or not _ENV_VAR_NAME_RE.match(cleaned):
            raise ValueError(
                "api_key_env must be a valid environment variable name, never a raw API key"
            )
        return cleaned

    @model_validator(mode="after")
    def _validate_provider_requirements(self) -> ModelConfig:
        if self.provider == "openai_compat" and self.base_url is None:
            raise ValueError("base_url is required when provider is 'openai_compat'")
        return self

    def resolve_api_key(self) -> SecretStr | None:
        """Resolve the API key from os.environ at call time without storing it on the model."""
        if self.api_key_env is None:
            return None
        raw = os.environ.get(self.api_key_env, "").strip()
        if not raw:
            return None
        return SecretStr(raw)


def load_models_config(path: str | Path = "models.yaml") -> dict[str, ModelConfig]:
    """Load and validate model configurations from a YAML file keyed by model_id."""
    config_path = Path(path)
    raw_data: Any = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    if raw_data is None:
        return {}

    entries: list[Any]
    if isinstance(raw_data, dict):
        if "models" not in raw_data:
            raise ValueError("YAML mapping must contain a top-level 'models' key")
        models_section = raw_data["models"]
        if isinstance(models_section, list):
            entries = models_section
        elif isinstance(models_section, dict):
            entries = [
                {"model_id": mid, **cfg} if isinstance(cfg, dict) and "model_id" not in cfg else cfg
                for mid, cfg in models_section.items()
            ]
        else:
            raise TypeError("'models' key in YAML must map to a list or mapping")
    elif isinstance(raw_data, list):
        entries = raw_data
    else:
        raise TypeError("Models YAML root must be a mapping or list")

    registry: dict[str, ModelConfig] = {}
    for entry in entries:
        cfg = ModelConfig.model_validate(entry)
        if cfg.model_id in registry:
            raise ValueError(f"Duplicate model_id in configuration: {cfg.model_id!r}")
        registry[cfg.model_id] = cfg
    return registry
