"""Optional in-process LocalInferenceEngine bridge implementing LLMProvider (Phase 3.4).

Performs ZERO PyTorch, CUDA, or Transformers imports. Only wraps an already-constructed
local engine object when ``LOCAL_INFERENCE_ENABLED=true``.
"""

from __future__ import annotations

import asyncio
import inspect
import time
from collections.abc import AsyncIterator
from typing import Any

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


_GENERIC_JSON_DIRECTIVE = (
    "Respond ONLY with a valid RFC 8259 JSON object matching the user's requested keys, "
    "types, and values. Do NOT wrap your output in markdown code fences or add extra text."
)


def _supports_param(fn: Any, param_name: str) -> bool:
    try:
        params = inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return False
    return param_name in params or any(
        p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()
    )


def _resolve_local_json_directive(
    context: str,
    response_format_type: str,
    supports_json_mode: bool,
) -> tuple[str, bool]:
    """Selects legacy JSON envelope mode vs raw-text vs generic JSON directive."""
    if response_format_type in ("json_object", "json_schema"):
        # Preserve legacy gateway AIStructuredOutput envelope when explicitly targeted.
        if "intent_category" in context and "confidence_score" in context:
            return context, True
        if supports_json_mode:
            combined = f"{context}\n\n{_GENERIC_JSON_DIRECTIVE}".strip() if context else _GENERIC_JSON_DIRECTIVE
            return combined, False
        return context, True
    return context, False


def _extract_valid_usage_dict(raw_usage: Any) -> dict[str, int] | None:
    if not isinstance(raw_usage, dict):
        return None
    prompt_t = raw_usage.get("prompt_tokens")
    comp_t = raw_usage.get("completion_tokens")
    if (
        isinstance(prompt_t, int)
        and not isinstance(prompt_t, bool)
        and prompt_t >= 0
        and isinstance(comp_t, int)
        and not isinstance(comp_t, bool)
        and comp_t >= 0
    ):
        total_t = raw_usage.get("total_tokens")
        if not (isinstance(total_t, int) and not isinstance(total_t, bool) and total_t >= prompt_t + comp_t):
            total_t = prompt_t + comp_t
        return {
            "prompt_tokens": prompt_t,
            "completion_tokens": comp_t,
            "total_tokens": total_t,
        }
    return None


def _messages_to_context_prompt_history(
    req: InferenceRequest,
) -> tuple[str, str, list[dict[str, str]]]:
    system_parts: list[str] = []
    history: list[dict[str, str]] = []
    user_prompt = ""

    for msg in req.messages:
        if msg.role in ("system", "developer"):
            system_parts.append(msg.content)
        elif msg.role in ("user", "assistant"):
            history.append({"role": msg.role, "content": msg.content})

    if history and history[-1]["role"] == "user":
        user_prompt = history.pop()["content"]
    elif req.messages:
        user_prompt = req.messages[-1].content

    return "\n\n".join(system_parts), user_prompt, history


class LocalEngineProvider:
    """Thin ``LLMProvider`` adapter over the optional legacy ``LocalInferenceEngine``."""

    def __init__(
        self,
        local_engine: Any,
        *,
        provider_id: str = "local_qwen",
        model_id: str | None = None,
    ) -> None:
        self.provider_id = provider_id
        self._engine = local_engine
        self.model_id = model_id or str(getattr(local_engine, "model_id", "local-default"))
        self._closed = False
        self._capabilities = ProviderCapabilities(
            supports_streaming=False,
            supports_json_object=True,
            supports_json_schema=False,
            supports_tool_calling=False,
            supports_tools_with_json_schema=False,
            supports_usage_in_stream=False,
            supports_reasoning_effort=False,
            supports_system_role=True,
            max_context_tokens=4096,
            max_output_tokens=1024,
            privacy_tier="local_private",
        )

    @property
    def engine(self) -> Any:
        return self._engine

    def _invoke_sync(
        self,
        context: str,
        prompt: str,
        conversation_history: list[dict[str, str]],
        *,
        response_format_type: str = "text",
        max_tokens: int | None = None,
        temperature: float | None = None,
    ) -> tuple[str, Any, bool, dict[str, int] | None]:
        fn = getattr(self._engine, "generate_with_status", None)
        use_status = fn is not None
        callable_fn = fn if use_status else self._engine.generate

        supports_json_mode = _supports_param(callable_fn, "json_mode")
        effective_context, effective_json_mode = _resolve_local_json_directive(
            context, response_format_type, supports_json_mode
        )

        kwargs: dict[str, Any] = {}
        if _supports_param(callable_fn, "conversation_history"):
            kwargs["conversation_history"] = conversation_history
        if max_tokens is not None and _supports_param(callable_fn, "max_new_tokens"):
            kwargs["max_new_tokens"] = int(max_tokens)
        if supports_json_mode:
            kwargs["json_mode"] = effective_json_mode
        if temperature is not None and _supports_param(callable_fn, "temperature"):
            kwargs["temperature"] = float(temperature)

        # Clear any stale usage before invoking so failed or legacy calls never reuse prior counts.
        if hasattr(self._engine, "last_usage"):
            try:
                self._engine.last_usage = None
            except Exception:
                pass

        if use_status:
            raw_text, transition_scores, was_truncated = callable_fn(
                effective_context, prompt, **kwargs
            )
        else:
            raw_text, transition_scores = callable_fn(effective_context, prompt, **kwargs)
            was_truncated = False

        reported_usage = _extract_valid_usage_dict(getattr(self._engine, "last_usage", None))
        return raw_text, transition_scores, bool(was_truncated), reported_usage

    async def generate(self, req: InferenceRequest) -> InferenceResponse:
        if self._closed or self._engine is None:
            raise ProviderError(
                ProviderErrorCode.PROVIDER_UNAVAILABLE,
                "Local inference engine is unavailable.",
                provider_id=self.provider_id,
            )

        context, prompt, history = _messages_to_context_prompt_history(req)
        fmt_type = req.response_format.type if req.response_format is not None else "text"
        start = time.perf_counter()
        try:
            raw_text, transition_scores, was_truncated, reported_usage = await asyncio.to_thread(
                self._invoke_sync,
                context,
                prompt,
                history,
                response_format_type=fmt_type,
                max_tokens=req.max_tokens,
                temperature=req.temperature,
            )
        except Exception as exc:
            raise ProviderError(
                ProviderErrorCode.PROVIDER_UNAVAILABLE,
                f"Local inference failed ({type(exc).__name__}).",
                provider_id=self.provider_id,
            ) from exc

        latency_ms = round((time.perf_counter() - start) * 1000.0, 2)
        usage = self.normalize_usage(reported_usage, req, raw_text)
        return InferenceResponse(
            content=raw_text,
            provider_id=self.provider_id,
            model=req.model or self.model_id,
            finish_reason="length" if was_truncated else "stop",
            usage=usage,
            request_id=req.request_id,
            trace_id=req.trace_id,
            latency_ms=latency_ms,
            raw_metadata={
                "transition_scores": transition_scores,
                "was_truncated": bool(was_truncated),
            },
        )

    async def stream(self, req: InferenceRequest) -> AsyncIterator[StreamChunk]:
        raise ProviderError(
            ProviderErrorCode.INVALID_REQUEST,
            "Streaming is not supported by the local in-process engine.",
            provider_id=self.provider_id,
        )
        # Keep this an async generator for Protocol conformance
        if False:  # pragma: no cover
            yield StreamChunk()

    async def health_check(self) -> ProviderHealth:
        if self._closed or self._engine is None:
            return ProviderHealth(
                provider_id=self.provider_id,
                status="unavailable",
                detail="Local inference engine is not loaded.",
            )
        device = getattr(self._engine, "device", "unknown")
        return ProviderHealth(
            provider_id=self.provider_id,
            status="healthy",
            detail=f"Local engine loaded on device '{device}'.",
        )

    async def list_models(self) -> list[ModelDescriptor]:
        return [
            ModelDescriptor(
                model_id=self.model_id,
                provider_id=self.provider_id,
                capabilities=self._capabilities,
                display_name=self.model_id,
            )
        ]

    def get_capabilities(self, model_id: str) -> ProviderCapabilities:
        if model_id and model_id != self.model_id and model_id != "local-default":
            raise ProviderError(
                ProviderErrorCode.MODEL_NOT_FOUND,
                f"Model '{model_id}' is not loaded on '{self.provider_id}'.",
                provider_id=self.provider_id,
                http_status=404,
            )
        return self._capabilities

    def normalize_usage(
        self,
        raw_usage: dict[str, Any] | None,
        req: InferenceRequest,
        output_text: str,
    ) -> UsageMetrics:
        valid = _extract_valid_usage_dict(raw_usage)
        if valid is not None:
            return UsageMetrics(
                prompt_tokens=valid["prompt_tokens"],
                completion_tokens=valid["completion_tokens"],
                cached_tokens=0,
                total_tokens=valid["total_tokens"],
                estimated=False,
                estimated_cost_usd=None,
            )
        prompt_chars = sum(len(m.content) for m in req.messages)
        prompt_t = max(1, (prompt_chars + 3) // 4) if prompt_chars else 0
        completion_t = max(1, (len(output_text) + 3) // 4) if output_text else 0
        return UsageMetrics(
            prompt_tokens=prompt_t,
            completion_tokens=completion_t,
            cached_tokens=0,
            total_tokens=prompt_t + completion_t,
            estimated=True,
            estimated_cost_usd=None,
        )

    async def close(self) -> None:
        self._closed = True
