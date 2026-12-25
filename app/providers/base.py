"""Provider-independent LLM contracts, error taxonomy, and protocol (Phase 3.1).

Zero vendor SDK imports, zero network calls, zero ML/GPU dependencies.
"""

from __future__ import annotations

import re
from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from datetime import datetime, timezone
from decimal import Decimal
from enum import Enum
from typing import Any, Literal, Protocol, runtime_checkable

from pydantic import BaseModel, ConfigDict, Field, model_validator

# Best-effort scrubbing for common credential patterns before logging or surfacing errors.
_SECRET_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"(?i)(bearer\s+)[A-Za-z0-9._~+/=-]{8,}"), r"\1[REDACTED]"),
    (re.compile(r"\bgsk_[A-Za-z0-9_-]{8,}"), "[REDACTED_KEY]"),
    (re.compile(r"\bsk-[A-Za-z0-9_-]{8,}"), "[REDACTED_KEY]"),
    (re.compile(r"\baog_(?:live|test|dev)_[A-Za-z0-9_-]{8,}"), "[REDACTED_KEY]"),
    (
        re.compile(r"(?i)\b(api[_-]?key|access[_-]?token|secret|password|authorization)(\s*[:=]\s*)(['\"]?)[^\s\"',;}]+\3"),
        r"\1\2\3[REDACTED]\3",
    ),
)


def redact_secrets(text: str) -> str:
    """Redacts common credential patterns from error/diagnostic strings."""
    cleaned = text or ""
    for pattern, repl in _SECRET_PATTERNS:
        cleaned = pattern.sub(repl, cleaned)
    return cleaned

PrivacyTier = Literal[
    "local_private",
    "zdr_verified",
    "standard_no_train",
    "training_allowed",
]

MessageRole = Literal["system", "developer", "user", "assistant", "tool"]

ResponseFormatType = Literal["text", "json_object", "json_schema"]


class ProviderErrorCode(str, Enum):
    AUTH_ERROR = "auth_error"
    RATE_LIMITED = "rate_limited"
    QUOTA_EXCEEDED = "quota_exceeded"
    MODEL_NOT_FOUND = "model_not_found"
    CONTEXT_LENGTH_EXCEEDED = "context_length"
    INVALID_REQUEST = "invalid_request"
    CONTENT_FILTERED = "content_filtered"
    TIMEOUT = "timeout"
    PROVIDER_UNAVAILABLE = "unavailable"
    CANCELLED = "cancelled"
    INVALID_RESPONSE = "invalid_response"


# Explicit, centralized error behavior policy (single source of truth).
RETRYABLE_ERROR_CODES: frozenset[ProviderErrorCode] = frozenset({
    ProviderErrorCode.RATE_LIMITED,
    ProviderErrorCode.TIMEOUT,
    ProviderErrorCode.PROVIDER_UNAVAILABLE,
    ProviderErrorCode.INVALID_RESPONSE,
})

FALLBACK_ELIGIBLE_ERROR_CODES: frozenset[ProviderErrorCode] = frozenset({
    ProviderErrorCode.RATE_LIMITED,
    ProviderErrorCode.QUOTA_EXCEEDED,
    ProviderErrorCode.MODEL_NOT_FOUND,
    ProviderErrorCode.TIMEOUT,
    ProviderErrorCode.PROVIDER_UNAVAILABLE,
    ProviderErrorCode.INVALID_RESPONSE,
})

# Only true service-availability failures trip a provider's circuit breaker.
# Caller bugs, context overflows, content filters, auth mistakes, and cancellations do NOT.
BREAKER_TRIP_ERROR_CODES: frozenset[ProviderErrorCode] = frozenset({
    ProviderErrorCode.TIMEOUT,
    ProviderErrorCode.PROVIDER_UNAVAILABLE,
})


class ProviderError(Exception):
    """Normalized, secret-safe error raised by all LLMProvider implementations."""

    def __init__(
        self,
        code: ProviderErrorCode,
        message: str,
        *,
        provider_id: str = "unknown",
        http_status: int | None = None,
        retry_after_seconds: float | None = None,
        retryable: bool | None = None,
        fallback_eligible: bool | None = None,
        trips_circuit_breaker: bool | None = None,
    ) -> None:
        safe_msg = redact_secrets(message or code.value).strip()[:300]
        super().__init__(safe_msg)
        self.code = code
        self.message = safe_msg
        self.provider_id = provider_id
        self.http_status = http_status
        self.retry_after_seconds = retry_after_seconds
        self.retryable = (
            (code in RETRYABLE_ERROR_CODES) if retryable is None else bool(retryable)
        )
        self.fallback_eligible = (
            (code in FALLBACK_ELIGIBLE_ERROR_CODES)
            if fallback_eligible is None
            else bool(fallback_eligible)
        )
        self.trips_circuit_breaker = (
            (code in BREAKER_TRIP_ERROR_CODES)
            if trips_circuit_breaker is None
            else bool(trips_circuit_breaker)
        )

    def __str__(self) -> str:
        status_part = f" http={self.http_status}" if self.http_status is not None else ""
        return f"[{self.provider_id}:{self.code.value}{status_part}] {self.message}"


class ChatMessage(BaseModel):
    model_config = ConfigDict(frozen=True)

    role: MessageRole
    content: str = Field(..., max_length=100_000)
    name: str | None = Field(default=None, max_length=64)
    tool_call_id: str | None = Field(default=None, max_length=128)

    def __repr__(self) -> str:
        return f"ChatMessage(role={self.role!r}, content_len={len(self.content)})"

    def __str__(self) -> str:
        return self.__repr__()


class ResponseFormatSpec(BaseModel):
    model_config = ConfigDict(frozen=True)

    type: ResponseFormatType = "text"
    json_schema: dict[str, Any] | None = None
    schema_name: str | None = Field(default=None, max_length=64)

    @model_validator(mode="after")
    def _validate_schema(self) -> "ResponseFormatSpec":
        if self.type == "json_schema" and not self.json_schema:
            raise ValueError("json_schema payload is required when type='json_schema'.")
        if self.type != "json_schema" and self.json_schema is not None:
            raise ValueError("json_schema may only be provided when type='json_schema'.")
        return self


class InferenceRequest(BaseModel):
    model_config = ConfigDict(frozen=True)

    messages: tuple[ChatMessage, ...] = Field(..., min_length=1)
    model: str = Field(..., min_length=1, max_length=128)
    temperature: float = Field(default=0.2, ge=0.0, le=2.0)
    max_tokens: int = Field(default=512, ge=1, le=65_536)
    stream: bool = False
    response_format: ResponseFormatSpec = Field(default_factory=ResponseFormatSpec)
    tools: tuple[dict[str, Any], ...] = ()
    stop: tuple[str, ...] = ()
    timeout_seconds: float | None = Field(default=None, gt=0.0, le=300.0)
    request_id: str = ""
    trace_id: str = ""
    metadata: dict[str, Any] = Field(default_factory=dict)

    def __repr__(self) -> str:
        return (
            f"InferenceRequest(model={self.model!r}, messages={len(self.messages)}, "
            f"stream={self.stream!r}, response_format={self.response_format.type!r}, "
            f"request_id={self.request_id!r}, trace_id={self.trace_id!r})"
        )

    def __str__(self) -> str:
        return self.__repr__()


@dataclass(frozen=True)
class ProviderCapabilities:
    supports_streaming: bool = True
    supports_json_object: bool = True
    supports_json_schema: bool = False
    supports_tool_calling: bool = False
    supports_tools_with_json_schema: bool = False
    supports_usage_in_stream: bool = False
    supports_reasoning_effort: bool = False
    supports_system_role: bool = True
    max_context_tokens: int = 8192
    max_output_tokens: int = 4096
    privacy_tier: PrivacyTier = "standard_no_train"


def is_pii_allowed_for_provider(
    capabilities: ProviderCapabilities,
    *,
    zdr_approved_by_policy: bool = False,
) -> bool:
    """Centralized PII privacy gate (Phase 3.0 decision #6).

    - ``local_private``: always eligible for PII workloads.
    - ``zdr_verified``: eligible ONLY when explicitly approved by platform policy.
    - ``standard_no_train`` / ``training_allowed``: NEVER eligible for PII.
    """
    if capabilities.privacy_tier == "local_private":
        return True
    if capabilities.privacy_tier == "zdr_verified" and zdr_approved_by_policy:
        return True
    return False


@dataclass(frozen=True)
class UsageMetrics:
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cached_tokens: int = 0
    total_tokens: int = 0
    estimated: bool = False
    # None means pricing is unknown — NEVER silently report 0.0 for unpriced models.
    estimated_cost_usd: Decimal | None = None

    def __post_init__(self) -> None:
        if (
            self.prompt_tokens < 0
            or self.completion_tokens < 0
            or self.cached_tokens < 0
            or self.total_tokens < 0
        ):
            raise ValueError("Token usage counts must be non-negative.")


@dataclass(frozen=True)
class InferenceResponse:
    content: str
    provider_id: str
    model: str
    finish_reason: str = "stop"
    usage: UsageMetrics | None = None
    tool_calls: tuple[dict[str, Any], ...] = ()
    request_id: str = ""
    trace_id: str = ""
    latency_ms: float | None = None
    raw_metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class StreamChunk:
    delta_text: str = ""
    finish_reason: str | None = None
    tool_call_delta: dict[str, Any] | None = None
    tool_call_deltas: tuple[dict[str, Any], ...] = ()
    usage: UsageMetrics | None = None
    error: ProviderError | None = None
    provider_id: str = ""
    model: str = ""


@dataclass(frozen=True)
class ModelDescriptor:
    model_id: str
    provider_id: str
    capabilities: ProviderCapabilities
    display_name: str | None = None


@dataclass(frozen=True)
class ProviderHealth:
    provider_id: str
    status: Literal["healthy", "degraded", "unavailable", "unverified"]
    checked_at: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )
    latency_ms: float | None = None
    detail: str = ""


@runtime_checkable
class LLMProvider(Protocol):
    """Asynchronous provider-independent LLM interface (ADR-003)."""

    provider_id: str

    async def generate(self, req: InferenceRequest) -> InferenceResponse: ...

    def stream(self, req: InferenceRequest) -> AsyncIterator[StreamChunk]: ...

    async def health_check(self) -> ProviderHealth: ...

    async def list_models(self) -> list[ModelDescriptor]: ...

    def get_capabilities(self, model_id: str) -> ProviderCapabilities: ...

    def normalize_usage(
        self,
        raw_usage: dict[str, Any] | None,
        req: InferenceRequest,
        output_text: str,
    ) -> UsageMetrics: ...

    async def close(self) -> None: ...
