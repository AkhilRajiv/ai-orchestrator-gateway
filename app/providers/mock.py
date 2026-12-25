"""Deterministic in-memory MockProvider implementing LLMProvider (Phase 3.1).

Makes zero network calls, requires zero credentials, and is safe for CI,
unit tests, contract suites, and router simulations.
"""

from __future__ import annotations

import asyncio
import math
from collections.abc import AsyncIterator, Callable
from typing import Any, Literal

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

ResponseSpec = str | Callable[[InferenceRequest], str]


def _estimate_tokens(text: str) -> int:
    if not text:
        return 0
    return max(1, math.ceil(len(text) / 4))


class MockProvider:
    """Configurable deterministic mock implementing the ``LLMProvider`` protocol."""

    def __init__(
        self,
        *,
        provider_id: str = "mock",
        default_response: ResponseSpec = "Mock response.",
        responses: list[ResponseSpec] | None = None,
        models: dict[str, ProviderCapabilities] | None = None,
        latency_seconds: float = 0.0,
        chunk_size: int = 8,
        failures: list[ProviderError] | None = None,
        always_fail: ProviderError | None = None,
        cancel_after_chunks: int | None = None,
        usage_override: UsageMetrics | None = None,
        omit_usage: bool = False,
        health_status: Literal["healthy", "degraded", "unavailable", "unverified"] = "healthy",
        pricing_table: PricingTable | None = None,
    ) -> None:
        self.provider_id = provider_id
        self._default_response = default_response
        self._response_queue = list(responses or [])
        self._models: dict[str, ProviderCapabilities] = dict(
            models or {"mock-default": ProviderCapabilities(privacy_tier="local_private")}
        )
        self._latency_seconds = max(0.0, float(latency_seconds))
        self._chunk_size = max(1, int(chunk_size))
        self._failure_queue = list(failures or [])
        self._always_fail = always_fail
        self._cancel_after_chunks = cancel_after_chunks
        self._usage_override = usage_override
        self._omit_usage = bool(omit_usage)
        self._health_status = health_status
        self._pricing_table = pricing_table
        self.closed = False
        # Non-secret call log for test assertions (never stores raw prompt bodies)
        self.calls: list[dict[str, Any]] = []

    def _record_call(self, req: InferenceRequest, *, stream: bool) -> None:
        self.calls.append({
            "model": req.model,
            "stream": stream,
            "message_count": len(req.messages),
            "request_id": req.request_id,
            "trace_id": req.trace_id,
            "response_format": req.response_format.type,
        })

    def _pop_error(self) -> ProviderError | None:
        if self._always_fail is not None:
            return self._always_fail
        if self._failure_queue:
            return self._failure_queue.pop(0)
        return None

    def _next_text(self, req: InferenceRequest) -> str:
        spec = self._response_queue.pop(0) if self._response_queue else self._default_response
        return spec(req) if callable(spec) else str(spec)

    def _ensure_model_known(self, model_id: str) -> ProviderCapabilities:
        caps = self._models.get(model_id)
        if caps is None:
            raise ProviderError(
                ProviderErrorCode.MODEL_NOT_FOUND,
                f"Model '{model_id}' is not configured on mock provider '{self.provider_id}'.",
                provider_id=self.provider_id,
                http_status=404,
            )
        return caps

    def _build_usage(self, req: InferenceRequest, output_text: str) -> UsageMetrics | None:
        if self._omit_usage:
            return None
        if self._usage_override is not None:
            cost = (
                self._pricing_table.estimate_cost(self.provider_id, req.model, self._usage_override)
                if self._pricing_table is not None
                else self._usage_override.estimated_cost_usd
            )
            return UsageMetrics(
                prompt_tokens=self._usage_override.prompt_tokens,
                completion_tokens=self._usage_override.completion_tokens,
                cached_tokens=self._usage_override.cached_tokens,
                total_tokens=self._usage_override.total_tokens,
                estimated=self._usage_override.estimated,
                estimated_cost_usd=cost,
            )
        return self.normalize_usage(None, req, output_text)

    async def generate(self, req: InferenceRequest) -> InferenceResponse:
        if self.closed:
            raise ProviderError(
                ProviderErrorCode.PROVIDER_UNAVAILABLE,
                "Mock provider has been closed.",
                provider_id=self.provider_id,
            )
        self._record_call(req, stream=False)
        if self._latency_seconds > 0:
            await asyncio.sleep(self._latency_seconds)

        err = self._pop_error()
        if err is not None:
            raise err

        self._ensure_model_known(req.model)
        text = self._next_text(req)
        usage = self._build_usage(req, text)
        return InferenceResponse(
            content=text,
            provider_id=self.provider_id,
            model=req.model,
            finish_reason="stop",
            usage=usage,
            request_id=req.request_id,
            trace_id=req.trace_id,
            latency_ms=round(self._latency_seconds * 1000.0, 2),
        )

    async def stream(self, req: InferenceRequest) -> AsyncIterator[StreamChunk]:
        if self.closed:
            raise ProviderError(
                ProviderErrorCode.PROVIDER_UNAVAILABLE,
                "Mock provider has been closed.",
                provider_id=self.provider_id,
            )
        self._record_call(req, stream=True)
        if self._latency_seconds > 0:
            await asyncio.sleep(self._latency_seconds)

        err = self._pop_error()
        if err is not None:
            raise err

        caps = self._ensure_model_known(req.model)
        if not caps.supports_streaming:
            raise ProviderError(
                ProviderErrorCode.INVALID_REQUEST,
                f"Model '{req.model}' does not support streaming.",
                provider_id=self.provider_id,
                http_status=400,
            )

        text = self._next_text(req)
        parts = [text[i : i + self._chunk_size] for i in range(0, len(text), self._chunk_size)] or [""]
        for idx, part in enumerate(parts, start=1):
            if self._cancel_after_chunks is not None and idx > self._cancel_after_chunks:
                raise ProviderError(
                    ProviderErrorCode.CANCELLED,
                    "Simulated stream cancellation.",
                    provider_id=self.provider_id,
                )
            yield StreamChunk(
                delta_text=part,
                provider_id=self.provider_id,
                model=req.model,
            )
            await asyncio.sleep(0)

        final_usage = self._build_usage(req, text) if caps.supports_usage_in_stream else None
        yield StreamChunk(
            delta_text="",
            finish_reason="stop",
            usage=final_usage,
            provider_id=self.provider_id,
            model=req.model,
        )

    async def health_check(self) -> ProviderHealth:
        return ProviderHealth(
            provider_id=self.provider_id,
            status="unavailable" if self.closed else self._health_status,
            latency_ms=round(self._latency_seconds * 1000.0, 2),
            detail="Deterministic mock provider.",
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
        return self._ensure_model_known(model_id)

    def normalize_usage(
        self,
        raw_usage: dict[str, Any] | None,
        req: InferenceRequest,
        output_text: str,
    ) -> UsageMetrics:
        if raw_usage:
            prompt_t = max(0, int(raw_usage.get("prompt_tokens", 0)))
            completion_t = max(0, int(raw_usage.get("completion_tokens", 0)))
            cached_t = max(0, int(raw_usage.get("cached_tokens", 0)))
            total_t = max(0, int(raw_usage.get("total_tokens", prompt_t + completion_t)))
            estimated = False
        else:
            prompt_chars = sum(len(m.content) for m in req.messages)
            prompt_t = _estimate_tokens("x" * prompt_chars)
            completion_t = _estimate_tokens(output_text)
            cached_t = 0
            total_t = prompt_t + completion_t
            estimated = True

        base = UsageMetrics(
            prompt_tokens=prompt_t,
            completion_tokens=completion_t,
            cached_tokens=cached_t,
            total_tokens=total_t,
            estimated=estimated,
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
            estimated=base.estimated,
            estimated_cost_usd=cost,
        )

    async def close(self) -> None:
        self.closed = True
