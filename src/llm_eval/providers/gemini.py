from __future__ import annotations

import asyncio
import inspect
import os
import time
from typing import Any

import httpx
from google import genai
from google.genai import errors, types
from pydantic import SecretStr

from llm_eval.interfaces import BaseProvider
from llm_eval.models import ModelResponse, TokenUsage
from llm_eval.providers.config import ModelConfig
from llm_eval.providers.utils import (
    ProviderCallError,
    compute_cost_usd,
    execute_with_retry,
    is_retryable_status,
    scrub_secrets,
)


def _parse_gemini_usage(usage_meta: Any, *, included_in_output: bool) -> TokenUsage:
    """Extract TokenUsage including thoughts_token_count from Gemini usage_metadata."""
    if usage_meta is None:
        return TokenUsage(
            input_tokens=0,
            output_tokens=0,
            reasoning_tokens=0,
            reasoning_included_in_output=included_in_output,
        )

    if isinstance(usage_meta, dict):
        prompt_raw = usage_meta.get("prompt_token_count", 0)
        cached_raw = usage_meta.get("cached_content_token_count", 0)
        candidates_raw = usage_meta.get("candidates_token_count", 0)
        thoughts_raw = usage_meta.get("thoughts_token_count")
        if thoughts_raw is None:
            thoughts_raw = usage_meta.get("reasoning_tokens", 0)
    else:
        prompt_raw = getattr(usage_meta, "prompt_token_count", 0)
        cached_raw = getattr(usage_meta, "cached_content_token_count", 0)
        candidates_raw = getattr(usage_meta, "candidates_token_count", 0)
        thoughts_raw = getattr(usage_meta, "thoughts_token_count", None)
        if thoughts_raw is None:
            thoughts_raw = getattr(usage_meta, "reasoning_tokens", 0)

    input_tokens = max(0, int(prompt_raw or 0))
    cached_input_tokens = min(input_tokens, max(0, int(cached_raw or 0)))
    output_tokens = max(0, int(candidates_raw or 0))
    reasoning_tokens = max(0, int(thoughts_raw or 0))

    if included_in_output and reasoning_tokens > output_tokens:
        output_tokens = output_tokens + reasoning_tokens

    return TokenUsage(
        input_tokens=input_tokens,
        cached_input_tokens=cached_input_tokens,
        output_tokens=output_tokens,
        reasoning_tokens=reasoning_tokens,
        reasoning_included_in_output=included_in_output,
    )


def _extract_chunk_text(response_or_chunk: Any) -> str:
    """Safely extract text from a Gemini GenerateContentResponse or mock chunk."""
    text_val = getattr(response_or_chunk, "text", None)
    if isinstance(text_val, str):
        return text_val
    return ""


def _has_thought_part(response_or_chunk: Any) -> bool:
    """Detect whether a streaming chunk carries model thought parts before visible text."""
    candidates = getattr(response_or_chunk, "candidates", None)
    if not isinstance(candidates, list) or not candidates:
        return False
    content = getattr(candidates[0], "content", None)
    parts = getattr(content, "parts", None)
    if not isinstance(parts, list):
        return False
    return any(bool(getattr(part, "thought", False)) for part in parts)


class GeminiAdapter(BaseProvider):
    """Async provider adapter for Google Gemini models via google-genai."""

    def __init__(
        self,
        config: ModelConfig,
        *,
        client: Any | None = None,
        max_retries: int = 3,
        base_delay_sec: float = 0.5,
        max_delay_sec: float = 8.0,
    ) -> None:
        if config.provider != "gemini":
            raise ValueError(
                f"GeminiAdapter requires provider='gemini', got {config.provider!r}"
            )
        self._cfg = config
        self._injected_client = client
        self._max_retries = max_retries
        self._base_delay_sec = base_delay_sec
        self._max_delay_sec = max_delay_sec

    @property
    def model_id(self) -> str:
        return self._cfg.model_id

    @property
    def config(self) -> ModelConfig:
        return self._cfg

    @property
    def max_concurrency(self) -> int:
        return self._cfg.max_concurrency

    def _zero_usage(self) -> TokenUsage:
        return TokenUsage(
            input_tokens=0,
            output_tokens=0,
            reasoning_tokens=0,
            reasoning_included_in_output=self._cfg.reasoning_included_in_output,
        )

    def _resolve_call_api_key(self) -> tuple[SecretStr | None, str]:
        if self._cfg.api_key_env is not None:
            return self._cfg.resolve_api_key(), self._cfg.api_key_env
        for fallback_env in ("GEMINI_API_KEY", "GOOGLE_API_KEY"):
            raw = os.environ.get(fallback_env, "").strip()
            if raw:
                return SecretStr(raw), fallback_env
        return None, "GEMINI_API_KEY"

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
        overall_start = time.perf_counter()

        secret_key: SecretStr | None = None
        if self._injected_client is None:
            secret_key, env_name = self._resolve_call_api_key()
            if secret_key is None:
                elapsed_ms = (time.perf_counter() - overall_start) * 1000.0
                return ModelResponse(
                    task_id=task_id,
                    model_id=self.model_id,
                    trial_index=trial_index,
                    raw_text="",
                    streamed=False,
                    ttft_ms=None,
                    total_latency_ms=elapsed_ms,
                    tokens_per_sec=None,
                    usage=self._zero_usage(),
                    estimated_usd_cost=0.0,
                    error=scrub_secrets(
                        f"Missing required API key in environment variable: {env_name}"
                    ),
                )

        http_opts = types.HttpOptions(
            timeout=max(1, int(timeout_sec * 1000)),
            base_url=self._cfg.base_url,
        )
        gen_config = types.GenerateContentConfig(
            temperature=temperature,
            max_output_tokens=max_tokens,
            http_options=http_opts,
        )

        created_client: genai.Client | None = None
        if self._injected_client is not None:
            active_client: Any = self._injected_client
        else:
            assert secret_key is not None
            created_client = genai.Client(
                api_key=secret_key.get_secret_value(),
                http_options=http_opts,
            )
            active_client = created_client

        async def _attempt() -> tuple[str, float | None, float, TokenUsage]:
            attempt_start = time.perf_counter()
            try:
                if stream:
                    return await asyncio.wait_for(
                        self._run_stream_attempt(
                            active_client=active_client,
                            prompt=prompt,
                            gen_config=gen_config,
                            attempt_start=attempt_start,
                        ),
                        timeout=timeout_sec,
                    )
                return await asyncio.wait_for(
                    self._run_non_stream_attempt(
                        active_client=active_client,
                        prompt=prompt,
                        gen_config=gen_config,
                        attempt_start=attempt_start,
                    ),
                    timeout=timeout_sec,
                )
            except ProviderCallError:
                raise
            except errors.APIError as exc:
                status_code = int(getattr(exc, "code", 0) or 0)
                raise ProviderCallError(
                    f"Gemini API error ({status_code}): {exc}",
                    retryable=is_retryable_status(status_code),
                    status_code=status_code or None,
                ) from exc
            except httpx.HTTPStatusError as exc:
                code = exc.response.status_code
                raise ProviderCallError(
                    f"Gemini HTTP {code}: {exc}",
                    retryable=is_retryable_status(code),
                    status_code=code,
                ) from exc
            except (httpx.TimeoutException, TimeoutError) as exc:
                raise ProviderCallError(
                    f"Gemini request timed out: {exc}",
                    retryable=True,
                ) from exc
            except (httpx.RequestError, ConnectionError) as exc:
                raise ProviderCallError(
                    f"Gemini network error: {exc}",
                    retryable=True,
                ) from exc

        try:
            raw_text, ttft_ms, attempt_latency_ms, usage = await execute_with_retry(
                _attempt,
                max_retries=self._max_retries,
                base_delay_sec=self._base_delay_sec,
                max_delay_sec=self._max_delay_sec,
            )
            total_latency_ms = max(
                attempt_latency_ms,
                (time.perf_counter() - overall_start) * 1000.0,
            )
            if ttft_ms is not None:
                ttft_ms = min(ttft_ms, total_latency_ms)

            tokens_per_sec: float | None = None
            if attempt_latency_ms > 0.0 and usage.billable_output_tokens > 0:
                tokens_per_sec = usage.billable_output_tokens / (attempt_latency_ms / 1000.0)

            cost_usd = compute_cost_usd(usage, self._cfg)
            return ModelResponse(
                task_id=task_id,
                model_id=self.model_id,
                trial_index=trial_index,
                raw_text=raw_text,
                streamed=stream,
                ttft_ms=ttft_ms,
                total_latency_ms=total_latency_ms,
                tokens_per_sec=tokens_per_sec,
                usage=usage,
                estimated_usd_cost=cost_usd,
                error=None,
            )
        except ProviderCallError as exc:
            elapsed_ms = (time.perf_counter() - overall_start) * 1000.0
            return ModelResponse(
                task_id=task_id,
                model_id=self.model_id,
                trial_index=trial_index,
                raw_text="",
                streamed=False,
                ttft_ms=None,
                total_latency_ms=elapsed_ms,
                tokens_per_sec=None,
                usage=self._zero_usage(),
                estimated_usd_cost=0.0,
                error=exc.scrubbed_message,
            )
        except Exception as exc:  # noqa: BLE001
            elapsed_ms = (time.perf_counter() - overall_start) * 1000.0
            return ModelResponse(
                task_id=task_id,
                model_id=self.model_id,
                trial_index=trial_index,
                raw_text="",
                streamed=False,
                ttft_ms=None,
                total_latency_ms=elapsed_ms,
                tokens_per_sec=None,
                usage=self._zero_usage(),
                estimated_usd_cost=0.0,
                error=scrub_secrets(f"Unexpected Gemini provider error: {exc}"),
            )
        finally:
            if created_client is not None:
                aio_client = getattr(created_client, "aio", None)
                aclose_fn = getattr(aio_client, "aclose", None)
                if callable(aclose_fn):
                    res = aclose_fn()
                    if inspect.isawaitable(res):
                        await res

    async def _run_non_stream_attempt(
        self,
        *,
        active_client: Any,
        prompt: str,
        gen_config: types.GenerateContentConfig,
        attempt_start: float,
    ) -> tuple[str, float | None, float, TokenUsage]:
        response = await active_client.aio.models.generate_content(
            model=self._cfg.model_name,
            contents=prompt,
            config=gen_config,
        )
        raw_text = _extract_chunk_text(response)
        usage_meta = getattr(response, "usage_metadata", None)
        usage = _parse_gemini_usage(
            usage_meta,
            included_in_output=self._cfg.reasoning_included_in_output,
        )
        attempt_latency_ms = (time.perf_counter() - attempt_start) * 1000.0
        return raw_text, None, attempt_latency_ms, usage

    async def _run_stream_attempt(
        self,
        *,
        active_client: Any,
        prompt: str,
        gen_config: types.GenerateContentConfig,
        attempt_start: float,
    ) -> tuple[str, float | None, float, TokenUsage]:
        stream_or_coro = active_client.aio.models.generate_content_stream(
            model=self._cfg.model_name,
            contents=prompt,
            config=gen_config,
        )
        stream_iter = (
            await stream_or_coro if inspect.isawaitable(stream_or_coro) else stream_or_coro
        )

        ttft_ms: float | None = None
        text_chunks: list[str] = []
        last_usage_meta: Any = None

        async for chunk in stream_iter:
            piece = _extract_chunk_text(chunk)
            if ttft_ms is None and (piece or _has_thought_part(chunk)):
                ttft_ms = (time.perf_counter() - attempt_start) * 1000.0
            if piece:
                text_chunks.append(piece)

            chunk_usage = getattr(chunk, "usage_metadata", None)
            if chunk_usage is not None:
                last_usage_meta = chunk_usage

        attempt_latency_ms = (time.perf_counter() - attempt_start) * 1000.0
        if ttft_ms is not None:
            ttft_ms = min(ttft_ms, attempt_latency_ms)

        usage = _parse_gemini_usage(
            last_usage_meta,
            included_in_output=self._cfg.reasoning_included_in_output,
        )
        return "".join(text_chunks), ttft_ms, attempt_latency_ms, usage
