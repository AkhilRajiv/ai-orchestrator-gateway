"""Lightweight asynchronous OpenAI-compatible HTTP provider adapter (Phase 3.3.2).

Built directly on ``httpx.AsyncClient`` (no LiteLLM, zero vendor SDKs).
Never logs API keys, Authorization headers, raw upstream error messages, or user prompts.
"""

from __future__ import annotations

import asyncio
import json
import math
import re
import time
from collections.abc import AsyncIterator
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from typing import Any

import httpx

from app.providers.base import (
    InferenceRequest,
    InferenceResponse,
    ModelDescriptor,
    ProviderCapabilities,
    ProviderError,
    ProviderErrorCode,
    ProviderHealth,
    StreamChunk,
    UsageMetrics,
)
from app.providers.pricing import PricingTable
from app.providers.security import (
    resolve_and_validate_provider_host,
    validate_extra_headers,
    validate_provider_base_url,
)

_DEFAULT_MAX_RESPONSE_BYTES = 2 * 1024 * 1024  # 2 MiB safety cap
_HEALTH_MAX_RESPONSE_BYTES = 64 * 1024  # 64 KiB cap for /models probes
_MAX_RETRY_AFTER_SECONDS = 300.0
_SAFE_CODE_RE = re.compile(r"^[A-Za-z0-9_.:-]{1,48}$")


def _parse_retry_after(value: str | None) -> float | None:
    if not value:
        return None
    raw = value.strip()
    try:
        secs = float(raw)
        if math.isfinite(secs) and secs >= 0.0:
            return min(secs, _MAX_RETRY_AFTER_SECONDS)
    except ValueError:
        pass
    try:
        dt = parsedate_to_datetime(raw)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        delta = (dt - datetime.now(timezone.utc)).total_seconds()
        if math.isfinite(delta):
            return min(max(0.0, delta), _MAX_RETRY_AFTER_SECONDS)
    except Exception:
        return None
    return None


def _estimate_tokens(text: str) -> int:
    if not text:
        return 0
    return max(1, math.ceil(len(text) / 4))


def _safe_nonneg_int(val: Any) -> int | None:
    """Strictly parses a non-negative integer, rejecting booleans, floats, and bad strings."""
    if isinstance(val, bool) or val is None:
        return None
    if isinstance(val, int):
        return val if val >= 0 else None
    if isinstance(val, str):
        s = val.strip()
        if s.isdigit():
            return int(s)
    return None


def _extract_error_classification(body_bytes: bytes) -> tuple[str | None, str]:
    """Extracts structured ``(safe_code_or_type, internal_msg_lower)`` from JSON error bodies.

    CRITICAL: ``internal_msg_lower`` MUST ONLY be used for local error-code classification.
    It must NEVER be placed in exception messages, logs, or API responses.
    """
    try:
        payload = json.loads(body_bytes.decode("utf-8", errors="ignore"))
    except Exception:
        return None, ""
    if not isinstance(payload, dict):
        return None, ""
    err = payload.get("error")
    if isinstance(err, dict):
        raw_code = str(err.get("code") or err.get("type") or "").strip()
        safe_code = raw_code if _SAFE_CODE_RE.match(raw_code) else None
        internal_msg = str(err.get("message") or "").lower()
        return safe_code, internal_msg
    if isinstance(err, str):
        return None, err.lower()
    return None, ""


class OpenAICompatibleAdapter:
    """Async ``LLMProvider`` adapter for OpenAI ``/v1/chat/completions`` endpoints."""

    def __init__(
        self,
        *,
        provider_id: str,
        base_url: str,
        api_key: str | None = None,
        models: dict[str, ProviderCapabilities] | None = None,
        pricing_table: PricingTable | None = None,
        extra_headers: dict[str, str] | None = None,
        app_env: str = "development",
        allow_http_local: bool = False,
        allowed_private_hosts: tuple[str, ...] = (),
        connect_timeout: float = 5.0,
        read_timeout: float = 30.0,
        write_timeout: float = 10.0,
        pool_timeout: float = 5.0,
        max_retries: int = 0,
        max_retry_sleep_seconds: float = 1.0,
        max_response_bytes: int = _DEFAULT_MAX_RESPONSE_BYTES,
        health_max_response_bytes: int = _HEALTH_MAX_RESPONSE_BYTES,
        enforce_dns_egress_check: bool = False,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        clean_id = (provider_id or "").strip().lower()
        if not clean_id:
            raise ValueError("provider_id must not be empty.")
        if max_retries < 0 or max_retries > 2:
            raise ValueError("max_retries must be between 0 and 2.")
        if max_retry_sleep_seconds < 0.0:
            raise ValueError("max_retry_sleep_seconds must be >= 0.0.")
        if max_response_bytes < 1024:
            raise ValueError("max_response_bytes must be >= 1024.")
        if health_max_response_bytes < 256:
            raise ValueError("health_max_response_bytes must be >= 256.")

        env = (app_env or "development").strip().lower()
        if env in ("staging", "production") and not models:
            raise ValueError(
                "Staging/production OpenAICompatibleAdapter requires an explicit models map."
            )

        self.provider_id = clean_id
        self._app_env = env
        self._allow_http_local = bool(allow_http_local)
        self._allowed_private_hosts = tuple(allowed_private_hosts)
        self._enforce_dns_egress_check = bool(enforce_dns_egress_check and transport is None)
        self.base_url = validate_provider_base_url(
            base_url,
            app_env=env,
            allow_http_local=allow_http_local,
            allowed_private_hosts=allowed_private_hosts,
        )
        # Stored privately and excluded from __repr__ / error messages / health responses.
        self._api_key = (api_key or "").strip() or None
        self._models: dict[str, ProviderCapabilities] = dict(models or {})
        self._pricing_table = pricing_table
        self._extra_headers = validate_extra_headers(extra_headers)
        self._max_retries = int(max_retries)
        self._max_retry_sleep_seconds = float(max_retry_sleep_seconds)
        self._max_response_bytes = int(max_response_bytes)
        self._health_max_response_bytes = int(health_max_response_bytes)
        self._timeout = httpx.Timeout(
            connect=connect_timeout,
            read=read_timeout,
            write=write_timeout,
            pool=pool_timeout,
        )
        self._client = httpx.AsyncClient(
            timeout=self._timeout,
            transport=transport,
            follow_redirects=False,  # Prevent SSRF redirect bypasses
        )
        self._closed = False

    def __repr__(self) -> str:
        return (
            f"OpenAICompatibleAdapter(provider_id={self.provider_id!r}, "
            f"base_url={self.base_url!r}, auth_configured={self._api_key is not None}, "
            f"models={sorted(self._models.keys())!r})"
        )

    def _build_headers(self) -> dict[str, str]:
        headers = {
            "Content-Type": "application/json",
            "Accept": "application/json",
            **self._extra_headers,
        }
        if self._api_key:
            headers["Authorization"] = f"Bearer {self._api_key}"
        return headers

    def _ensure_model_capabilities(self, model_id: str) -> ProviderCapabilities:
        if not self._models:
            return ProviderCapabilities()
        caps = self._models.get(model_id)
        if caps is None:
            raise ProviderError(
                ProviderErrorCode.MODEL_NOT_FOUND,
                f"Model '{model_id}' is not configured on provider '{self.provider_id}'.",
                provider_id=self.provider_id,
                http_status=404,
            )
        return caps

    def _validate_request_capabilities(
        self, req: InferenceRequest, caps: ProviderCapabilities
    ) -> None:
        if req.stream and not caps.supports_streaming:
            raise ProviderError(
                ProviderErrorCode.INVALID_REQUEST,
                f"Model '{req.model}' does not support streaming.",
                provider_id=self.provider_id,
                http_status=400,
            )
        if req.response_format.type == "json_schema" and not caps.supports_json_schema:
            raise ProviderError(
                ProviderErrorCode.INVALID_REQUEST,
                f"Model '{req.model}' does not support strict json_schema output.",
                provider_id=self.provider_id,
                http_status=400,
            )
        if req.response_format.type == "json_object" and not caps.supports_json_object:
            raise ProviderError(
                ProviderErrorCode.INVALID_REQUEST,
                f"Model '{req.model}' does not support json_object output.",
                provider_id=self.provider_id,
                http_status=400,
            )
        if req.tools and not caps.supports_tool_calling:
            raise ProviderError(
                ProviderErrorCode.INVALID_REQUEST,
                f"Model '{req.model}' does not support tool calling.",
                provider_id=self.provider_id,
                http_status=400,
            )
        if (
            req.tools
            and req.response_format.type == "json_schema"
            and not caps.supports_tools_with_json_schema
        ):
            raise ProviderError(
                ProviderErrorCode.INVALID_REQUEST,
                f"Model '{req.model}' does not support tools combined with json_schema.",
                provider_id=self.provider_id,
                http_status=400,
            )

    def _build_payload(
        self,
        req: InferenceRequest,
        caps: ProviderCapabilities,
        *,
        stream: bool,
    ) -> dict[str, Any]:
        messages: list[dict[str, Any]] = []
        for m in req.messages:
            role = m.role
            if role == "system" and not caps.supports_system_role:
                role = "user"
            entry: dict[str, Any] = {"role": role, "content": m.content}
            if m.name:
                entry["name"] = m.name
            if m.tool_call_id:
                entry["tool_call_id"] = m.tool_call_id
            messages.append(entry)

        payload: dict[str, Any] = {
            "model": req.model,
            "messages": messages,
            "temperature": req.temperature,
            "max_tokens": min(req.max_tokens, caps.max_output_tokens),
            "stream": stream,
        }
        if req.stop:
            payload["stop"] = list(req.stop)
        if req.tools:
            payload["tools"] = list(req.tools)
        if req.response_format.type == "json_object":
            payload["response_format"] = {"type": "json_object"}
        elif req.response_format.type == "json_schema":
            payload["response_format"] = {
                "type": "json_schema",
                "json_schema": {
                    "name": req.response_format.schema_name or "structured_output",
                    "schema": req.response_format.json_schema,
                    "strict": True,
                },
            }
        if stream and caps.supports_usage_in_stream:
            payload["stream_options"] = {"include_usage": True}
        return payload

    def _map_http_error(
        self,
        status_code: int,
        headers: httpx.Headers,
        body_bytes: bytes,
    ) -> ProviderError:
        """Maps HTTP errors to fixed safe summaries + optional structured code (never raw error.message)."""
        retry_after = _parse_retry_after(headers.get("retry-after"))
        safe_code, internal_msg_l = _extract_error_classification(body_bytes)
        code_suffix = f" ({safe_code})" if safe_code else ""
        class_l = f"{safe_code or ''} {internal_msg_l}"

        if status_code in (401, 403):
            return ProviderError(
                ProviderErrorCode.AUTH_ERROR,
                f"Provider authentication failed{code_suffix}.",
                provider_id=self.provider_id,
                http_status=status_code,
            )
        if status_code == 404:
            return ProviderError(
                ProviderErrorCode.MODEL_NOT_FOUND,
                f"Requested model not found on provider{code_suffix}.",
                provider_id=self.provider_id,
                http_status=status_code,
            )
        if status_code == 429:
            if any(k in class_l for k in ("insufficient_quota", "quota", "billing", "exceeded your current quota")):
                return ProviderError(
                    ProviderErrorCode.QUOTA_EXCEEDED,
                    f"Provider quota exceeded{code_suffix}.",
                    provider_id=self.provider_id,
                    http_status=status_code,
                    retry_after_seconds=retry_after,
                )
            return ProviderError(
                ProviderErrorCode.RATE_LIMITED,
                f"Provider rate limit exceeded{code_suffix}.",
                provider_id=self.provider_id,
                http_status=status_code,
                retry_after_seconds=retry_after,
            )
        if status_code in (400, 422):
            if any(k in class_l for k in ("context length", "maximum context", "too many tokens", "context_length")):
                return ProviderError(
                    ProviderErrorCode.CONTEXT_LENGTH_EXCEEDED,
                    f"Request exceeds model context length{code_suffix}.",
                    provider_id=self.provider_id,
                    http_status=status_code,
                )
            if any(k in class_l for k in ("content filter", "content_filter", "safety", "policy violation")):
                return ProviderError(
                    ProviderErrorCode.CONTENT_FILTERED,
                    f"Request blocked by provider content filter{code_suffix}.",
                    provider_id=self.provider_id,
                    http_status=status_code,
                )
            return ProviderError(
                ProviderErrorCode.INVALID_REQUEST,
                f"Provider rejected request as invalid{code_suffix}.",
                provider_id=self.provider_id,
                http_status=status_code,
            )
        if status_code >= 500:
            return ProviderError(
                ProviderErrorCode.PROVIDER_UNAVAILABLE,
                f"Provider service error{code_suffix}.",
                provider_id=self.provider_id,
                http_status=status_code,
                retry_after_seconds=retry_after,
            )
        return ProviderError(
            ProviderErrorCode.INVALID_RESPONSE,
            f"Unexpected upstream status {status_code}{code_suffix}.",
            provider_id=self.provider_id,
            http_status=status_code,
        )

    def _map_transport_error(self, exc: Exception) -> ProviderError:
        if isinstance(exc, httpx.TimeoutException):
            return ProviderError(
                ProviderErrorCode.TIMEOUT,
                "Provider request timed out.",
                provider_id=self.provider_id,
            )
        if isinstance(exc, httpx.HTTPError):
            return ProviderError(
                ProviderErrorCode.PROVIDER_UNAVAILABLE,
                "Unable to connect to provider endpoint.",
                provider_id=self.provider_id,
            )
        return ProviderError(
            ProviderErrorCode.INVALID_RESPONSE,
            "Unexpected error processing provider response.",
            provider_id=self.provider_id,
        )

    def _estimated_usage(self, req: InferenceRequest, output_text: str) -> UsageMetrics:
        prompt_chars = sum(len(m.content) for m in req.messages)
        prompt_t = _estimate_tokens("x" * prompt_chars)
        completion_t = _estimate_tokens(output_text)
        base = UsageMetrics(
            prompt_tokens=prompt_t,
            completion_tokens=completion_t,
            cached_tokens=0,
            total_tokens=prompt_t + completion_t,
            estimated=True,
        )
        cost = (
            self._pricing_table.estimate_cost(self.provider_id, req.model, base)
            if self._pricing_table is not None
            else None
        )
        return UsageMetrics(
            prompt_tokens=base.prompt_tokens,
            completion_tokens=base.completion_tokens,
            cached_tokens=base.cached_tokens,
            total_tokens=base.total_tokens,
            estimated=True,
            estimated_cost_usd=cost,
        )

    def normalize_usage(
        self,
        raw_usage: dict[str, Any] | None,
        req: InferenceRequest,
        output_text: str,
    ) -> UsageMetrics:
        if isinstance(raw_usage, dict) and (
            "prompt_tokens" in raw_usage or "completion_tokens" in raw_usage
        ):
            prompt_t = _safe_nonneg_int(raw_usage.get("prompt_tokens"))
            completion_t = _safe_nonneg_int(raw_usage.get("completion_tokens"))
            if prompt_t is None or completion_t is None:
                return self._estimated_usage(req, output_text)

            prompt_details = raw_usage.get("prompt_tokens_details")
            cached_raw = (
                prompt_details.get("cached_tokens")
                if isinstance(prompt_details, dict)
                else raw_usage.get("cached_tokens")
            )
            cached_t = _safe_nonneg_int(cached_raw) or 0

            # Count thoughts/reasoning tokens as output if provider reports them separately.
            thoughts = _safe_nonneg_int(raw_usage.get("thoughts_token_count"))
            if thoughts is not None and thoughts > 0:
                completion_t += thoughts

            raw_total = _safe_nonneg_int(raw_usage.get("total_tokens"))
            total_t = max(raw_total if raw_total is not None else 0, prompt_t + completion_t)
            base = UsageMetrics(
                prompt_tokens=prompt_t,
                completion_tokens=completion_t,
                cached_tokens=cached_t,
                total_tokens=total_t,
                estimated=False,
            )
            cost = (
                self._pricing_table.estimate_cost(self.provider_id, req.model, base)
                if self._pricing_table is not None
                else None
            )
            return UsageMetrics(
                prompt_tokens=base.prompt_tokens,
                completion_tokens=base.completion_tokens,
                cached_tokens=base.cached_tokens,
                total_tokens=base.total_tokens,
                estimated=False,
                estimated_cost_usd=cost,
            )
        return self._estimated_usage(req, output_text)

    def _effective_timeout(self, req: InferenceRequest) -> httpx.Timeout:
        if req.timeout_seconds is None:
            return self._timeout
        return httpx.Timeout(
            connect=min(self._timeout.connect or req.timeout_seconds, req.timeout_seconds),
            read=req.timeout_seconds,
            write=min(self._timeout.write or req.timeout_seconds, req.timeout_seconds),
            pool=min(self._timeout.pool or req.timeout_seconds, req.timeout_seconds),
        )

    async def _check_egress_dns(self) -> None:
        if not self._enforce_dns_egress_check:
            return
        try:
            await asyncio.to_thread(
                resolve_and_validate_provider_host,
                self.base_url,
                app_env=self._app_env,
                allow_http_local=self._allow_http_local,
                allowed_private_hosts=self._allowed_private_hosts,
            )
        except ValueError as exc:
            raise ProviderError(
                ProviderErrorCode.INVALID_REQUEST,
                "Provider destination blocked by egress policy.",
                provider_id=self.provider_id,
                fallback_eligible=False,
                trips_circuit_breaker=False,
            ) from exc

    async def generate(self, req: InferenceRequest) -> InferenceResponse:
        if self._closed:
            raise ProviderError(
                ProviderErrorCode.PROVIDER_UNAVAILABLE,
                "Provider adapter has been closed.",
                provider_id=self.provider_id,
            )
        caps = self._ensure_model_capabilities(req.model)
        self._validate_request_capabilities(req, caps)
        await self._check_egress_dns()
        url = f"{self.base_url}/chat/completions"
        payload = self._build_payload(req, caps, stream=False)
        headers = self._build_headers()
        timeout = self._effective_timeout(req)
        start = time.perf_counter()

        last_err: ProviderError | None = None
        for attempt in range(self._max_retries + 1):
            try:
                async with self._client.stream(
                    "POST", url, json=payload, headers=headers, timeout=timeout
                ) as resp:
                    buf = bytearray()
                    async for chunk in resp.aiter_bytes():
                        buf.extend(chunk)
                        if len(buf) > self._max_response_bytes:
                            raise ProviderError(
                                ProviderErrorCode.INVALID_RESPONSE,
                                "Provider response exceeded maximum allowed size.",
                                provider_id=self.provider_id,
                                http_status=resp.status_code,
                            )
                    body = bytes(buf)
                    if resp.status_code >= 400:
                        raise self._map_http_error(resp.status_code, resp.headers, body)
                    return self._parse_completion_response(body, req, start)
            except ProviderError as err:
                last_err = err
                # Respect large Retry-After: do NOT retry prematurely; let policy fall back.
                if (
                    err.retry_after_seconds is not None
                    and err.retry_after_seconds > self._max_retry_sleep_seconds
                ):
                    raise
                if attempt < self._max_retries and err.retryable:
                    delay = err.retry_after_seconds if err.retry_after_seconds is not None else 0.05
                    await asyncio.sleep(min(delay, self._max_retry_sleep_seconds))
                    continue
                raise
            except (httpx.TimeoutException, httpx.HTTPError) as exc:
                mapped = self._map_transport_error(exc)
                last_err = mapped
                if attempt < self._max_retries and mapped.retryable:
                    await asyncio.sleep(min(0.05, self._max_retry_sleep_seconds))
                    continue
                raise mapped from exc

        assert last_err is not None
        raise last_err

    def _parse_completion_response(
        self,
        body: bytes,
        req: InferenceRequest,
        start_perf: float,
    ) -> InferenceResponse:
        try:
            data = json.loads(body.decode("utf-8"))
        except Exception as exc:
            raise ProviderError(
                ProviderErrorCode.INVALID_RESPONSE,
                "Provider returned malformed JSON.",
                provider_id=self.provider_id,
            ) from exc

        if not isinstance(data, dict):
            raise ProviderError(
                ProviderErrorCode.INVALID_RESPONSE,
                "Provider response root must be a JSON object.",
                provider_id=self.provider_id,
            )
        if "error" in data and data["error"]:
            safe_code, _ = _extract_error_classification(body)
            suffix = f" ({safe_code})" if safe_code else ""
            raise ProviderError(
                ProviderErrorCode.PROVIDER_UNAVAILABLE,
                f"Provider returned an error payload{suffix}.",
                provider_id=self.provider_id,
            )

        choices = data.get("choices")
        if not isinstance(choices, list) or not choices:
            raise ProviderError(
                ProviderErrorCode.INVALID_RESPONSE,
                "Provider response contained no choices.",
                provider_id=self.provider_id,
            )
        first = choices[0] if isinstance(choices[0], dict) else {}
        message = first.get("message") if isinstance(first.get("message"), dict) else {}
        finish_reason = str(first.get("finish_reason") or "stop")
        if finish_reason == "content_filter":
            raise ProviderError(
                ProviderErrorCode.CONTENT_FILTERED,
                "Provider filtered the generated response.",
                provider_id=self.provider_id,
            )

        raw_content = message.get("content")
        content = raw_content if isinstance(raw_content, str) else ""
        raw_tools = message.get("tool_calls")
        tool_calls = (
            tuple(tc for tc in raw_tools if isinstance(tc, dict))
            if isinstance(raw_tools, list)
            else ()
        )
        usage = self.normalize_usage(data.get("usage"), req, content)
        latency_ms = round((time.perf_counter() - start_perf) * 1000.0, 2)
        return InferenceResponse(
            content=content,
            provider_id=self.provider_id,
            model=str(data.get("model") or req.model),
            finish_reason=finish_reason,
            usage=usage,
            tool_calls=tool_calls,
            request_id=req.request_id,
            trace_id=req.trace_id,
            latency_ms=latency_ms,
        )

    async def stream(self, req: InferenceRequest) -> AsyncIterator[StreamChunk]:
        if self._closed:
            raise ProviderError(
                ProviderErrorCode.PROVIDER_UNAVAILABLE,
                "Provider adapter has been closed.",
                provider_id=self.provider_id,
            )
        caps = self._ensure_model_capabilities(req.model)
        self._validate_request_capabilities(req, caps)
        await self._check_egress_dns()
        url = f"{self.base_url}/chat/completions"
        payload = self._build_payload(req, caps, stream=True)
        headers = self._build_headers()
        headers["Accept"] = "text/event-stream"
        timeout = self._effective_timeout(req)

        total_bytes = 0
        accumulated_text: list[str] = []
        saw_done = False
        saw_finish_reason = False
        emitted_any = False

        stream_cm = self._client.stream(
            "POST", url, json=payload, headers=headers, timeout=timeout
        )
        try:
            resp = await stream_cm.__aenter__()
            if resp.status_code >= 400:
                err_buf = bytearray()
                async for b in resp.aiter_bytes():
                    err_buf.extend(b)
                    if len(err_buf) >= 65_536:
                        break
                raise self._map_http_error(resp.status_code, resp.headers, bytes(err_buf))

            data_lines: list[str] = []
            async for line in resp.aiter_lines():
                # Measure UTF-8 byte length, not Python character count.
                total_bytes += len(line.encode("utf-8")) + 1
                if total_bytes > self._max_response_bytes:
                    raise ProviderError(
                        ProviderErrorCode.INVALID_RESPONSE,
                        "Streaming response exceeded maximum allowed size.",
                        provider_id=self.provider_id,
                    )
                if line.startswith(":"):
                    continue  # SSE comment / keepalive
                if line == "":
                    if not data_lines:
                        continue
                    event_data = "\n".join(data_lines).strip()
                    data_lines.clear()
                    chunk = self._handle_sse_data(event_data, req, accumulated_text)
                    if chunk == "DONE":
                        saw_done = True
                        return
                    if chunk is not None:
                        if chunk.finish_reason is not None:
                            saw_finish_reason = True
                        emitted_any = True
                        yield chunk
                    continue
                if line.startswith("data:"):
                    data_lines.append(line[5:].lstrip())

            # Flush trailing event if stream ended without blank line separator.
            if data_lines:
                event_data = "\n".join(data_lines).strip()
                chunk = self._handle_sse_data(event_data, req, accumulated_text)
                if chunk == "DONE":
                    saw_done = True
                elif chunk is not None:
                    if chunk.finish_reason is not None:
                        saw_finish_reason = True
                    emitted_any = True
                    yield chunk

            # EOF without [DONE] or finish_reason MUST NOT silently appear successful.
            if not saw_done and not saw_finish_reason:
                incomplete_err = ProviderError(
                    ProviderErrorCode.INVALID_RESPONSE,
                    "Provider SSE stream ended prematurely without completion marker.",
                    provider_id=self.provider_id,
                )
                if not emitted_any:
                    raise incomplete_err
                yield StreamChunk(
                    error=incomplete_err,
                    provider_id=self.provider_id,
                    model=req.model,
                )
        except asyncio.CancelledError:
            raise
        except ProviderError:
            raise
        except (httpx.TimeoutException, httpx.HTTPError) as exc:
            raise self._map_transport_error(exc) from exc
        finally:
            await stream_cm.__aexit__(None, None, None)

    def _handle_sse_data(
        self,
        event_data: str,
        req: InferenceRequest,
        accumulated_text: list[str],
    ) -> StreamChunk | str | None:
        if not event_data:
            return None
        if event_data == "[DONE]":
            return "DONE"
        try:
            obj = json.loads(event_data)
        except Exception:
            return StreamChunk(
                error=ProviderError(
                    ProviderErrorCode.INVALID_RESPONSE,
                    "Malformed SSE event payload.",
                    provider_id=self.provider_id,
                ),
                provider_id=self.provider_id,
                model=req.model,
            )

        if not isinstance(obj, dict):
            return StreamChunk(
                error=ProviderError(
                    ProviderErrorCode.INVALID_RESPONSE,
                    "SSE event payload must be a JSON object.",
                    provider_id=self.provider_id,
                ),
                provider_id=self.provider_id,
                model=req.model,
            )
        if obj.get("error"):
            safe_code, _ = _extract_error_classification(event_data.encode("utf-8"))
            suffix = f" ({safe_code})" if safe_code else ""
            return StreamChunk(
                error=ProviderError(
                    ProviderErrorCode.PROVIDER_UNAVAILABLE,
                    f"Provider emitted an error in SSE stream{suffix}.",
                    provider_id=self.provider_id,
                ),
                provider_id=self.provider_id,
                model=req.model,
            )

        usage_obj = obj.get("usage")
        normalized_usage = (
            self.normalize_usage(usage_obj, req, "".join(accumulated_text))
            if isinstance(usage_obj, dict)
            else None
        )

        choices = obj.get("choices")
        delta_text = ""
        finish_reason: str | None = None
        tool_deltas: tuple[dict[str, Any], ...] = ()
        if isinstance(choices, list) and choices and isinstance(choices[0], dict):
            first = choices[0]
            delta = first.get("delta") if isinstance(first.get("delta"), dict) else {}
            if isinstance(delta.get("content"), str):
                delta_text = delta["content"]
                accumulated_text.append(delta_text)
            if isinstance(delta.get("tool_calls"), list) and delta["tool_calls"]:
                tool_deltas = tuple(tc for tc in delta["tool_calls"] if isinstance(tc, dict))
            if first.get("finish_reason") is not None:
                finish_reason = str(first["finish_reason"])

        if not delta_text and finish_reason is None and not tool_deltas and normalized_usage is None:
            return None

        return StreamChunk(
            delta_text=delta_text,
            finish_reason=finish_reason,
            tool_call_delta=tool_deltas[0] if tool_deltas else None,
            tool_call_deltas=tool_deltas,
            usage=normalized_usage,
            provider_id=self.provider_id,
            model=str(obj.get("model") or req.model),
        )

    async def health_check(self) -> ProviderHealth:
        if self._closed:
            return ProviderHealth(
                provider_id=self.provider_id,
                status="unavailable",
                detail="Adapter closed.",
            )
        start = time.perf_counter()
        try:
            await self._check_egress_dns()
            async with self._client.stream(
                "GET",
                f"{self.base_url}/models",
                headers=self._build_headers(),
            ) as resp:
                consumed = 0
                async for chunk in resp.aiter_bytes():
                    consumed += len(chunk)
                    if consumed > self._health_max_response_bytes:
                        latency_ms = round((time.perf_counter() - start) * 1000.0, 2)
                        return ProviderHealth(
                            provider_id=self.provider_id,
                            status="degraded",
                            latency_ms=latency_ms,
                            detail="Models endpoint response exceeded maximum allowed size.",
                        )
                latency_ms = round((time.perf_counter() - start) * 1000.0, 2)
                if resp.status_code == 200:
                    return ProviderHealth(
                        provider_id=self.provider_id,
                        status="healthy",
                        latency_ms=latency_ms,
                        detail="Models endpoint reachable.",
                    )
                if resp.status_code in (401, 403):
                    return ProviderHealth(
                        provider_id=self.provider_id,
                        status="unavailable",
                        latency_ms=latency_ms,
                        detail=f"Authentication rejected (HTTP {resp.status_code}).",
                    )
                return ProviderHealth(
                    provider_id=self.provider_id,
                    status="degraded",
                    latency_ms=latency_ms,
                    detail=f"Models endpoint returned HTTP {resp.status_code}.",
                )
        except Exception:
            latency_ms = round((time.perf_counter() - start) * 1000.0, 2)
            return ProviderHealth(
                provider_id=self.provider_id,
                status="unavailable",
                latency_ms=latency_ms,
                detail="Provider endpoint unreachable.",
            )

    async def list_models(self) -> list[ModelDescriptor]:
        return [
            ModelDescriptor(
                model_id=model_id,
                provider_id=self.provider_id,
                capabilities=caps,
            )
            for model_id, caps in self._models.items()
        ]

    def get_capabilities(self, model_id: str) -> ProviderCapabilities:
        return self._ensure_model_capabilities(model_id)

    async def close(self) -> None:
        if not self._closed:
            self._closed = True
            await self._client.aclose()
