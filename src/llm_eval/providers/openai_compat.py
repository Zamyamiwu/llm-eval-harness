from __future__ import annotations

import json
import time
from typing import Any

import httpx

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


def _extract_text_content(content: Any) -> str:
    """Normalize string or content-part array from OpenAI-compatible payloads."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, dict) and isinstance(item.get("text"), str):
                parts.append(item["text"])
            elif isinstance(item, str):
                parts.append(item)
        return "".join(parts)
    return ""


def _parse_openai_usage(usage_data: dict[str, Any], *, included_in_output: bool) -> TokenUsage:
    """Extract TokenUsage from an OpenAI-compatible usage dictionary."""
    input_tokens = max(0, int(usage_data.get("prompt_tokens") or 0))

    prompt_details = usage_data.get("prompt_tokens_details")
    cached_raw = 0
    if isinstance(prompt_details, dict):
        cached_raw = int(prompt_details.get("cached_tokens") or 0)
    cached_input_tokens = min(input_tokens, max(0, cached_raw))

    output_tokens = max(0, int(usage_data.get("completion_tokens") or 0))

    completion_details = usage_data.get("completion_tokens_details")
    reasoning_raw = 0
    if isinstance(completion_details, dict) and completion_details.get("reasoning_tokens") is not None:
        reasoning_raw = int(completion_details.get("reasoning_tokens") or 0)
    elif usage_data.get("reasoning_tokens") is not None:
        reasoning_raw = int(usage_data.get("reasoning_tokens") or 0)
    reasoning_tokens = max(0, reasoning_raw)

    if included_in_output and reasoning_tokens > output_tokens:
        output_tokens = reasoning_tokens

    return TokenUsage(
        input_tokens=input_tokens,
        cached_input_tokens=cached_input_tokens,
        output_tokens=output_tokens,
        reasoning_tokens=reasoning_tokens,
        reasoning_included_in_output=included_in_output,
    )


class OpenAICompatibleAdapter(BaseProvider):
    """Async provider adapter for OpenAI-compatible /chat/completions endpoints."""

    def __init__(
        self,
        config: ModelConfig,
        *,
        client: httpx.AsyncClient | None = None,
        max_retries: int = 3,
        base_delay_sec: float = 0.5,
        max_delay_sec: float = 8.0,
    ) -> None:
        if config.provider != "openai_compat":
            raise ValueError(
                f"OpenAICompatibleAdapter requires provider='openai_compat', got {config.provider!r}"
            )
        if not config.base_url:
            raise ValueError("OpenAICompatibleAdapter requires a non-empty base_url")

        self._cfg = config
        self._injected_client = client
        self._shared_client: httpx.AsyncClient | None = None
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

    def _get_client(self) -> httpx.AsyncClient:
        if self._injected_client is not None:
            return self._injected_client
        if self._shared_client is None or self._shared_client.is_closed:
            self._shared_client = httpx.AsyncClient()
        return self._shared_client

    async def aclose(self) -> None:
        """Close internally managed httpx.AsyncClient if one was created."""
        if self._shared_client is not None and not self._shared_client.is_closed:
            await self._shared_client.aclose()
            self._shared_client = None

    def _zero_usage(self) -> TokenUsage:
        return TokenUsage(
            input_tokens=0,
            output_tokens=0,
            reasoning_tokens=0,
            reasoning_included_in_output=self._cfg.reasoning_included_in_output,
        )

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

        headers: dict[str, str] = {"Content-Type": "application/json"}
        if self._cfg.api_key_env is not None:
            secret = self._cfg.resolve_api_key()
            if secret is None:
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
                        f"Missing required API key in environment variable: {self._cfg.api_key_env}"
                    ),
                )
            headers["Authorization"] = f"Bearer {secret.get_secret_value()}"

        assert self._cfg.base_url is not None
        url = f"{self._cfg.base_url.rstrip('/')}/chat/completions"

        payload: dict[str, Any] = {
            "model": self._cfg.model_name,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": temperature,
            "stream": stream,
        }
        if max_tokens is not None:
            payload["max_tokens"] = max_tokens
        if stream:
            payload["stream_options"] = {"include_usage": True}

        http_client = self._get_client()

        async def _attempt() -> tuple[str, float | None, float, TokenUsage]:
            attempt_start = time.perf_counter()
            try:
                if stream:
                    return await self._run_stream_attempt(
                        http_client=http_client,
                        url=url,
                        payload=payload,
                        headers=headers,
                        timeout_sec=timeout_sec,
                        attempt_start=attempt_start,
                    )
                return await self._run_non_stream_attempt(
                    http_client=http_client,
                    url=url,
                    payload=payload,
                    headers=headers,
                    timeout_sec=timeout_sec,
                    attempt_start=attempt_start,
                )
            except ProviderCallError:
                raise
            except (httpx.TimeoutException, TimeoutError) as exc:
                raise ProviderCallError(
                    f"OpenAI-compatible request timed out: {exc}",
                    retryable=True,
                ) from exc
            except (httpx.RequestError, ConnectionError) as exc:
                raise ProviderCallError(
                    f"OpenAI-compatible network error: {exc}",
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
                error=scrub_secrets(f"Unexpected provider error: {exc}"),
            )

    async def _run_non_stream_attempt(
        self,
        *,
        http_client: httpx.AsyncClient,
        url: str,
        payload: dict[str, Any],
        headers: dict[str, str],
        timeout_sec: float,
        attempt_start: float,
    ) -> tuple[str, float | None, float, TokenUsage]:
        response = await http_client.post(
            url,
            json=payload,
            headers=headers,
            timeout=timeout_sec,
        )
        if response.status_code >= 400:
            raise ProviderCallError(
                f"HTTP {response.status_code}: {response.text}",
                retryable=is_retryable_status(response.status_code),
                status_code=response.status_code,
            )

        try:
            body: Any = response.json()
        except ValueError as exc:
            raise ProviderCallError(
                f"Invalid JSON response: {response.text}",
                retryable=False,
            ) from exc

        if not isinstance(body, dict):
            raise ProviderCallError("Expected JSON object response", retryable=False)

        if err_obj := body.get("error"):
            err_code = int(err_obj.get("code", 0) or 0) if isinstance(err_obj, dict) else 0
            raise ProviderCallError(
                f"Provider error payload: {err_obj}",
                retryable=is_retryable_status(err_code) if err_code else False,
                status_code=err_code or None,
            )

        raw_text = ""
        choices = body.get("choices")
        if isinstance(choices, list) and choices:
            first_choice = choices[0]
            if isinstance(first_choice, dict):
                message = first_choice.get("message")
                if isinstance(message, dict):
                    raw_text = _extract_text_content(message.get("content"))

        usage_raw = body.get("usage")
        usage_dict = usage_raw if isinstance(usage_raw, dict) else {}
        usage = _parse_openai_usage(
            usage_dict,
            included_in_output=self._cfg.reasoning_included_in_output,
        )
        attempt_latency_ms = (time.perf_counter() - attempt_start) * 1000.0
        return raw_text, None, attempt_latency_ms, usage

    async def _run_stream_attempt(
        self,
        *,
        http_client: httpx.AsyncClient,
        url: str,
        payload: dict[str, Any],
        headers: dict[str, str],
        timeout_sec: float,
        attempt_start: float,
    ) -> tuple[str, float | None, float, TokenUsage]:
        async with http_client.stream(
            "POST",
            url,
            json=payload,
            headers=headers,
            timeout=timeout_sec,
        ) as response:
            if response.status_code >= 400:
                body_bytes = await response.aread()
                body_text = body_bytes.decode("utf-8", errors="replace")
                raise ProviderCallError(
                    f"HTTP {response.status_code}: {body_text}",
                    retryable=is_retryable_status(response.status_code),
                    status_code=response.status_code,
                )

            ttft_ms: float | None = None
            text_chunks: list[str] = []
            usage_dict: dict[str, Any] = {}

            async for raw_line in response.aiter_lines():
                line = raw_line.strip()
                if not line or line.startswith(":"):
                    continue
                if not line.startswith("data:"):
                    continue

                data_str = line[5:].strip()
                if data_str == "[DONE]":
                    break

                try:
                    chunk_obj: Any = json.loads(data_str)
                except ValueError as exc:
                    raise ProviderCallError(
                        f"Malformed SSE JSON chunk: {data_str}",
                        retryable=False,
                    ) from exc

                if not isinstance(chunk_obj, dict):
                    continue

                if err_obj := chunk_obj.get("error"):
                    err_code = int(err_obj.get("code", 0) or 0) if isinstance(err_obj, dict) else 0
                    raise ProviderCallError(
                        f"Stream error payload: {err_obj}",
                        retryable=is_retryable_status(err_code) if err_code else False,
                        status_code=err_code or None,
                    )

                choices = chunk_obj.get("choices")
                if isinstance(choices, list) and choices:
                    first_choice = choices[0]
                    if isinstance(first_choice, dict):
                        delta = first_choice.get("delta")
                        if isinstance(delta, dict):
                            content_piece = _extract_text_content(delta.get("content"))
                            reasoning_piece = delta.get("reasoning_content") or delta.get(
                                "reasoning"
                            )
                            has_reasoning = isinstance(reasoning_piece, str) and bool(
                                reasoning_piece
                            )
                            if ttft_ms is None and (content_piece or has_reasoning):
                                ttft_ms = (time.perf_counter() - attempt_start) * 1000.0
                            if content_piece:
                                text_chunks.append(content_piece)

                chunk_usage = chunk_obj.get("usage")
                if isinstance(chunk_usage, dict):
                    usage_dict = chunk_usage

            attempt_latency_ms = (time.perf_counter() - attempt_start) * 1000.0
            if ttft_ms is not None:
                ttft_ms = min(ttft_ms, attempt_latency_ms)

            usage = _parse_openai_usage(
                usage_dict,
                included_in_output=self._cfg.reasoning_included_in_output,
            )
            return "".join(text_chunks), ttft_ms, attempt_latency_ms, usage
