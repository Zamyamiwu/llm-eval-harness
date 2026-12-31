from __future__ import annotations

import json
from collections.abc import AsyncIterator
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx
import pytest
from google.genai import errors
from pydantic import ValidationError

from llm_eval.models import TokenUsage
from llm_eval.providers import (
    GeminiAdapter,
    ModelConfig,
    OpenAICompatibleAdapter,
    compute_cost_usd,
    create_provider,
    load_models_config,
    scrub_secrets,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_models_yaml_and_env_example_entries() -> None:
    configs = load_models_config(REPO_ROOT / "models.yaml")
    assert "ollama-qwen3b" in configs
    assert "ollama-qwen7b" in configs
    assert "ollama-llama" in configs
    assert "gemini-neon" in configs
    assert "gemini-carbon" in configs

    # Verify Purdue gemma4:26b-a4b openai_compat entry
    purdue_matches = [
        cfg
        for cfg in configs.values()
        if cfg.model_name == "gemma4:26b-a4b" and cfg.provider == "openai_compat"
    ]
    assert len(purdue_matches) == 1
    assert purdue_matches[0].api_key_env == "PURDUE_API_KEY"

    # Verify OpenRouter entry
    openrouter_matches = [
        cfg for cfg in configs.values() if cfg.base_url and "openrouter.ai" in cfg.base_url
    ]
    assert len(openrouter_matches) >= 1

    # Ensure no raw secrets exist in models.yaml or .env.example
    for filename in ("models.yaml", ".env.example"):
        content = (REPO_ROOT / filename).read_text(encoding="utf-8")
        assert scrub_secrets(content) == content


def test_model_config_url_and_secret_validation(monkeypatch: pytest.MonkeyPatch) -> None:
    valid = ModelConfig(
        model_id="local-ollama",
        provider="openai_compat",
        model_name="qwen2.5:14b",
        base_url="http://localhost:11434/v1/",
        api_key_env="TEST_PROVIDER_KEY",
        input_cost_per_1m=0.0,
        output_cost_per_1m=0.0,
    )
    assert valid.base_url == "http://localhost:11434/v1"

    monkeypatch.setenv("TEST_PROVIDER_KEY", "sk-live-secret1234567890")
    resolved = valid.resolve_api_key()
    assert resolved is not None
    assert resolved.get_secret_value() == "sk-live-secret1234567890"
    assert "sk-live" not in repr(resolved)
    assert "sk-live" not in valid.model_dump_json()

    # Reject non-http/https schemes, missing host, embedded credentials, query keys
    bad_urls = [
        "ftp://example.com/v1",
        "file:///etc/passwd",
        "ws://localhost:11434/v1",
        "javascript:alert(1)",
        "HTTP://example.com/v1",
        "http://",
        "https://user:pass@example.com/v1",
        "https://example.com/v1?key=AIzaSecretKey12345",
    ]
    for bad_url in bad_urls:
        with pytest.raises(ValidationError):
            ModelConfig(
                model_id="bad",
                provider="openai_compat",
                model_name="m",
                base_url=bad_url,
            )

    # openai_compat requires base_url
    with pytest.raises(ValidationError):
        ModelConfig(
            model_id="missing-url",
            provider="openai_compat",
            model_name="m",
            base_url=None,
        )

    # Reject raw API keys accidentally placed in api_key_env
    for raw_secret in ("sk-proj-1234567890abcdef", "AIzaSyA1234567890abcdef"):
        with pytest.raises(ValidationError):
            ModelConfig(
                model_id="bad-key-env",
                provider="gemini",
                model_name="gemini-2.5-flash",
                api_key_env=raw_secret,
            )


def test_scrub_secrets_comprehensive() -> None:
    raw_error = (
        "Request to https://generativelanguage.googleapis.com/v1beta/models?key=AIzaSyD9876543210abcdef&alt=sse "
        "failed with Authorization: Bearer eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9 "
        "and fallback token sk-or-v1-abcdef0123456789abcdef and key=my_query_secret"
    )
    scrubbed = scrub_secrets(raw_error)
    assert "AIzaSyD9876543210abcdef" not in scrubbed
    assert "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9" not in scrubbed
    assert "sk-or-v1-abcdef0123456789abcdef" not in scrubbed
    assert "my_query_secret" not in scrubbed
    assert "[REDACTED" in scrubbed
    # Idempotency check
    assert scrub_secrets(scrubbed) == scrubbed


def test_compute_cost_usd_reasoning_included_and_excluded() -> None:
    # Case 1: reasoning_included_in_output=True (OpenAI / OpenRouter convention)
    # 1M input @ $2, 1M completion (of which 600k are reasoning, 400k visible)
    cfg_included_same_rate = ModelConfig(
        model_id="oai-reasoner",
        provider="openai_compat",
        model_name="o3-mini",
        base_url="https://api.openai.com/v1",
        input_cost_per_1m=2.0,
        output_cost_per_1m=8.0,
        reasoning_cost_per_1m=0.0,  # Defaults to output_cost_per_1m without double-billing
        reasoning_included_in_output=True,
    )
    usage_included = TokenUsage(
        input_tokens=1_000_000,
        output_tokens=1_000_000,
        reasoning_tokens=600_000,
        reasoning_included_in_output=True,
    )
    # Total must be $2.0 + 1.0M * $8.0 = $10.0 (NOT $14.8!)
    assert compute_cost_usd(usage_included, cfg_included_same_rate) == pytest.approx(10.0)

    # Custom reasoning rate with included=True: 400k visible @ $8 ($3.2) + 600k reasoning @ $12 ($7.2) + $2.0 input = $12.4
    cfg_included_custom_rate = cfg_included_same_rate.model_copy(
        update={"reasoning_cost_per_1m": 12.0}
    )
    assert compute_cost_usd(usage_included, cfg_included_custom_rate) == pytest.approx(12.4)

    # Case 2: reasoning_included_in_output=False (Gemini thoughts_token_count convention)
    # 1M input @ $2, 400k visible candidates @ $8, 600k separate thoughts @ $12 -> $2.0 + $3.2 + $7.2 = $12.4
    cfg_excluded = ModelConfig(
        model_id="gemini-reasoner",
        provider="gemini",
        model_name="gemini-2.5-pro",
        input_cost_per_1m=2.0,
        output_cost_per_1m=8.0,
        reasoning_cost_per_1m=12.0,
        reasoning_included_in_output=False,
    )
    usage_excluded = TokenUsage(
        input_tokens=1_000_000,
        output_tokens=400_000,
        reasoning_tokens=600_000,
        reasoning_included_in_output=False,
    )
    assert compute_cost_usd(usage_excluded, cfg_excluded) == pytest.approx(12.4)

    # Default reasoning_cost_per_1m=0.0 with included=False bills thoughts at output_cost_per_1m ($8.0) -> $10.0
    cfg_excluded_default = cfg_excluded.model_copy(update={"reasoning_cost_per_1m": 0.0})
    assert compute_cost_usd(usage_excluded, cfg_excluded_default) == pytest.approx(10.0)


@pytest.mark.asyncio
async def test_openai_compat_streaming_ttft_and_non_streaming(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("MOCK_OAI_KEY", "sk-test-secret99999999")
    cfg = ModelConfig(
        model_id="mock-oai",
        provider="openai_compat",
        model_name="deepseek-r1",
        base_url="https://api.example.com/v1",
        api_key_env="MOCK_OAI_KEY",
        input_cost_per_1m=1.0,
        output_cost_per_1m=4.0,
        reasoning_cost_per_1m=4.0,
        reasoning_included_in_output=True,
    )

    def handler(request: httpx.Request) -> httpx.Response:
        assert str(request.url) == "https://api.example.com/v1/chat/completions"
        assert request.headers["Authorization"] == "Bearer sk-test-secret99999999"
        body = json.loads(request.content.decode("utf-8"))
        if body.get("stream"):
            sse_lines = [
                ": OPENROUTER PROCESSING\n\n",
                'data: {"choices":[{"delta":{"content":"Hello "}}]}\n\n',
                'data: {"choices":[{"delta":{"content":"world!"}}],"usage":{"prompt_tokens":100,"completion_tokens":50,"completion_tokens_details":{"reasoning_tokens":20}}}\n\n',
                "data: [DONE]\n\n",
            ]
            return httpx.Response(
                200,
                headers={"Content-Type": "text/event-stream"},
                content="".join(sse_lines).encode("utf-8"),
            )
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": "Non-stream reply"}}],
                "usage": {
                    "prompt_tokens": 100,
                    "completion_tokens": 50,
                    "completion_tokens_details": {"reasoning_tokens": 20},
                },
            },
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        adapter = OpenAICompatibleAdapter(cfg, client=client, base_delay_sec=0.001)

        stream_resp = await adapter.generate("Hi", task_id="t1", trial_index=0, stream=True)
        assert stream_resp.error is None
        assert stream_resp.raw_text == "Hello world!"
        assert stream_resp.streamed is True
        assert stream_resp.ttft_ms is not None
        assert 0.0 <= stream_resp.ttft_ms <= stream_resp.total_latency_ms
        assert stream_resp.usage.input_tokens == 100
        assert stream_resp.usage.output_tokens == 50
        assert stream_resp.usage.reasoning_tokens == 20
        assert stream_resp.usage.visible_output_tokens == 30
        assert stream_resp.usage.billable_output_tokens == 50

        non_stream_resp = await adapter.generate("Hi", task_id="t1", trial_index=1, stream=False)
        assert non_stream_resp.error is None
        assert non_stream_resp.raw_text == "Non-stream reply"
        assert non_stream_resp.streamed is False
        assert non_stream_resp.ttft_ms is None


@pytest.mark.asyncio
async def test_openai_compat_retry_on_429_vs_fail_fast_on_401() -> None:
    cfg = ModelConfig(
        model_id="retry-oai",
        provider="openai_compat",
        model_name="qwen2.5",
        base_url="http://localhost:11434/v1",
        api_key_env=None,
    )

    # 1. Retry on 429 twice, succeed on 3rd attempt
    attempts_429 = 0

    def handler_429(_request: httpx.Request) -> httpx.Response:
        nonlocal attempts_429
        attempts_429 += 1
        if attempts_429 < 3:
            return httpx.Response(429, text="Rate limited for Bearer tok_secret_abc123")
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": "Recovered"}}],
                "usage": {"prompt_tokens": 10, "completion_tokens": 5},
            },
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler_429)) as client_429:
        adapter_429 = OpenAICompatibleAdapter(
            cfg,
            client=client_429,
            max_retries=3,
            base_delay_sec=0.001,
            max_delay_sec=0.005,
        )
        ok_resp = await adapter_429.generate("test", task_id="t_retry", stream=False)
        assert attempts_429 == 3
        assert ok_resp.error is None
        assert ok_resp.raw_text == "Recovered"

    # 2. Fail fast on 401 (only 1 attempt, zero retries) AND scrub secrets from error
    attempts_401 = 0

    def handler_401(_request: httpx.Request) -> httpx.Response:
        nonlocal attempts_401
        attempts_401 += 1
        return httpx.Response(
            401,
            text="Invalid authentication: Bearer super_secret_token_999 or key sk-abcdefgh12345678",
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler_401)) as client_401:
        adapter_401 = OpenAICompatibleAdapter(
            cfg,
            client=client_401,
            max_retries=3,
            base_delay_sec=0.001,
        )
        err_resp = await adapter_401.generate("test", task_id="t_401", stream=False)
        assert attempts_401 == 1
        assert err_resp.error is not None
        assert "super_secret_token_999" not in err_resp.error
        assert "sk-abcdefgh12345678" not in err_resp.error
        assert "[REDACTED" in err_resp.error


@pytest.mark.asyncio
async def test_gemini_adapter_thoughts_extraction_retry_and_scrubbing() -> None:
    cfg = ModelConfig(
        model_id="gemini-test",
        provider="gemini",
        model_name="gemini-2.5-pro",
        input_cost_per_1m=1.25,
        output_cost_per_1m=10.0,
        reasoning_cost_per_1m=10.0,
        reasoning_included_in_output=False,
    )

    call_count = 0

    class FakeAsyncModels:
        async def generate_content(
            self, *, model: str, contents: Any, config: Any
        ) -> Any:
            nonlocal call_count
            call_count += 1
            if call_count == 1:
                raise errors.APIError(
                    429,
                    {"error": {"message": "Quota exceeded for key=AIzaSySecretGeminiKey12345"}},
                )
            assert model == "gemini-2.5-pro"
            assert contents == "Compute 6*7"
            assert config.temperature == 0.0
            return SimpleNamespace(
                text="42",
                usage_metadata=SimpleNamespace(
                    prompt_token_count=200,
                    cached_content_token_count=50,
                    candidates_token_count=100,
                    thoughts_token_count=300,
                ),
            )

        async def generate_content_stream(
            self, *, model: str, contents: Any, config: Any
        ) -> AsyncIterator[Any]:
            assert model == "gemini-2.5-pro"

            async def _gen() -> AsyncIterator[Any]:
                yield SimpleNamespace(text="4", usage_metadata=None)
                yield SimpleNamespace(
                    text="2",
                    usage_metadata=SimpleNamespace(
                        prompt_token_count=100,
                        cached_content_token_count=0,
                        candidates_token_count=20,
                        thoughts_token_count=80,
                    ),
                )

            return _gen()

    fake_client = SimpleNamespace(aio=SimpleNamespace(models=FakeAsyncModels()))
    adapter = GeminiAdapter(cfg, client=fake_client, max_retries=2, base_delay_sec=0.001)

    # Non-stream with 429 retry + thoughts_token_count extraction
    resp_non_stream = await adapter.generate("Compute 6*7", task_id="g1", stream=False)
    assert call_count == 2
    assert resp_non_stream.error is None
    assert resp_non_stream.raw_text == "42"
    assert resp_non_stream.ttft_ms is None
    assert resp_non_stream.usage.input_tokens == 200
    assert resp_non_stream.usage.cached_input_tokens == 50
    assert resp_non_stream.usage.output_tokens == 100
    assert resp_non_stream.usage.reasoning_tokens == 300
    assert resp_non_stream.usage.billable_output_tokens == 400
    expected_cost = (200 * 1.25 + 100 * 10.0 + 300 * 10.0) / 1_000_000.0
    assert resp_non_stream.estimated_usd_cost == pytest.approx(expected_cost)

    # Stream with ttft_ms + thoughts_token_count extraction
    resp_stream = await adapter.generate("Compute 6*7", task_id="g2", stream=True)
    assert resp_stream.error is None
    assert resp_stream.raw_text == "42"
    assert resp_stream.streamed is True
    assert resp_stream.ttft_ms is not None
    assert resp_stream.usage.reasoning_tokens == 80

    # Fail-fast on 401 with secret scrubbing
    auth_calls = 0

    class UnauthorizedAsyncModels:
        async def generate_content(self, **_kwargs: Any) -> Any:
            nonlocal auth_calls
            auth_calls += 1
            raise errors.APIError(
                401,
                {"error": {"message": "Unauthorized AIzaSyLeakedKey9876543210"}},
            )

    bad_client = SimpleNamespace(aio=SimpleNamespace(models=UnauthorizedAsyncModels()))
    bad_adapter = GeminiAdapter(cfg, client=bad_client, max_retries=3, base_delay_sec=0.001)
    unauth_resp = await bad_adapter.generate("Hi", task_id="g_401", stream=False)
    assert auth_calls == 1
    assert unauth_resp.error is not None
    assert "AIzaSyLeakedKey9876543210" not in unauth_resp.error
    assert "[REDACTED_API_KEY]" in unauth_resp.error


def test_registry_create_provider() -> None:
    oai_cfg = ModelConfig(
        model_id="oai",
        provider="openai_compat",
        model_name="llama3.1:8b",
        base_url="http://localhost:11434/v1",
    )
    gem_cfg = ModelConfig(
        model_id="gem",
        provider="gemini",
        model_name="gemini-2.5-flash",
    )
    assert isinstance(create_provider(oai_cfg), OpenAICompatibleAdapter)
    assert isinstance(create_provider(gem_cfg), GeminiAdapter)
