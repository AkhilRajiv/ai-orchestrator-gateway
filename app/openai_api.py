"""OpenAI-compatible /v1 API gateway surface (Phase 4.0).

Implements:
- ``GET /v1/models``
- ``POST /v1/chat/completions`` (non-streaming JSON and streaming SSE)

Reuses all existing Phase 1–3.5 modules without duplicating auth, routing,
provider, cache, guardrail, or metrics abstractions:
- Auth & tenancy: ``app.auth.dependencies.resolve_request_auth`` + ``TenantContext``
- Rate limiting: ``app.auth.dependencies.check_atomic_rate_limit`` + ``redis_rate_limit_key``
- Security & PII: ``app.guardrail.input_guardrail`` / ``OutputGuardrail`` + ``detect_and_mask_pii``
- Routing & policy: ``HybridRouter.provider_registry``, ``select_provider_candidates``,
  ``can_fallback_after_error``, per-provider ``CircuitBreaker``
- Semantic cache: ``vector_cache.search_cache`` (tenant-scoped) + ``audit_and_cache_response``
- Metrics & tracing: ``record_chat_metrics``, ``record_provider_inference_metrics``,
  ``record_provider_runtime_status``, ``CACHE_EVENTS_COUNTER``, ``start_span``
"""

from __future__ import annotations

import asyncio
import json
import time
from collections.abc import AsyncIterator
from datetime import datetime, timezone
from decimal import Decimal
from typing import Any, Literal
from uuid import UUID, uuid4

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, ConfigDict, Field, field_validator

from app.auth.context import (
    Permission,
    TenantContext,
    has_permission,
    has_scope,
    redis_rate_limit_key,
    redis_session_key,
    redis_tenant_rpm_key,
    redis_tenant_tpm_key,
)
from app.auth.dependencies import (
    check_atomic_rate_limit,
    reconcile_atomic_token_budget,
    reserve_atomic_token_budget,
    resolve_request_auth,
)
from app.config import settings
from app.database import audit_store
from app.guardrail import OutputGuardrail, input_guardrail
from app.metrics import (
    CACHE_EVENTS_COUNTER,
    record_chat_metrics,
    record_provider_inference_metrics,
    record_provider_runtime_status,
)
from app.nlp import detect_and_mask_pii, normalize_intent_category
from app.providers.base import (
    ChatMessage,
    InferenceRequest,
    LLMProvider,
    MessageRole,
    ProviderError,
    ProviderErrorCode,
    ResponseFormatSpec,
    UsageMetrics,
    redact_secrets,
)
from app.providers.factory import get_zdr_approved_providers, parse_csv_list
from app.providers.policy import (
    PolicyRequest,
    can_fallback_after_error,
    select_provider_candidates,
)
from app.tracing import (
    get_current_trace_id_hex,
    inject_trace_context,
    start_span,
)

MAX_MESSAGES = 64
MAX_TOTAL_PROMPT_CHARS = 32_000
MAX_STREAM_BYTES = 2 * 1024 * 1024  # 2 MiB hard streaming cap
MAX_STREAM_CAPTURE_CHARS = 64_000

router = APIRouter(prefix="/v1", tags=["openai-compatible"])

_deps: dict[str, Any] = {
    "redis_client": None,
    "vector_cache": None,
    "model_router": None,
    "audit_task": None,
    "classify_fn": None,
    "session_factory_fn": None,
}


def configure_openai_dependencies(
    *,
    redis_client: Any,
    vector_cache: Any,
    model_router: Any,
    audit_task: Any,
    classify_fn: Any,
    session_factory_fn: Any = None,
) -> None:
    _deps.update({
        "redis_client": redis_client,
        "vector_cache": vector_cache,
        "model_router": model_router,
        "audit_task": audit_task,
        "classify_fn": classify_fn,
        "session_factory_fn": session_factory_fn,
    })


# --- Request / Response Schemas ---

class OpenAIChatMessage(BaseModel):
    model_config = ConfigDict(extra="ignore")

    role: MessageRole
    content: str = Field(..., max_length=16_000)
    name: str | None = Field(default=None, max_length=64)
    tool_call_id: str | None = Field(default=None, max_length=128)


class ChatCompletionRequest(BaseModel):
    """OpenAI-compatible request schema. Explicitly ignores untrusted identity fields."""

    model_config = ConfigDict(extra="ignore")

    model: str | None = Field(default=None, min_length=1, max_length=128)
    messages: list[OpenAIChatMessage] = Field(..., min_length=1, max_length=MAX_MESSAGES)
    stream: bool = False
    temperature: float = Field(default=0.2, ge=0.0, le=2.0)
    max_tokens: int | None = Field(default=None, ge=1, le=8192)
    response_format: dict[str, Any] | None = None
    tools: list[dict[str, Any]] | None = None
    stop: str | list[str] | None = None
    conversation_id: UUID | None = None
    privacy_mode: Literal["cloud_allowed", "no_cache", "local_only"] | None = None
    store: bool = True

    @field_validator("messages")
    @classmethod
    def _validate_total_chars(cls, msgs: list[OpenAIChatMessage]) -> list[OpenAIChatMessage]:
        total = sum(len(m.content) for m in msgs)
        if total > MAX_TOTAL_PROMPT_CHARS:
            raise ValueError(
                f"Total message content exceeds maximum limit of {MAX_TOTAL_PROMPT_CHARS} characters."
            )
        return msgs


# --- Error Envelope Helpers ---

def _error_payload(
    *,
    code: str,
    message: str,
    error_type: str,
    trace_id: str,
) -> dict[str, Any]:
    return {
        "error": {
            "code": code,
            "message": redact_secrets(message)[:300],
            "type": error_type,
            "trace_id": trace_id,
        }
    }


def _error_response(
    *,
    status_code: int,
    code: str,
    message: str,
    error_type: str,
    trace_id: str,
) -> JSONResponse:
    return JSONResponse(
        status_code=status_code,
        content=_error_payload(
            code=code,
            message=message,
            error_type=error_type,
            trace_id=trace_id,
        ),
        headers={"X-Trace-Id": trace_id},
    )


def _map_provider_error(err: ProviderError) -> tuple[int, str, str]:
    """Maps normalized ``ProviderErrorCode`` to ``(http_status, error_type, safe_message)``."""
    mapping: dict[ProviderErrorCode, tuple[int, str, str]] = {
        ProviderErrorCode.AUTH_ERROR: (502, "provider_error", "Upstream provider authentication failed."),
        ProviderErrorCode.RATE_LIMITED: (429, "rate_limit_error", "Upstream provider rate limit exceeded."),
        ProviderErrorCode.QUOTA_EXCEEDED: (429, "rate_limit_error", "Upstream provider quota exceeded."),
        ProviderErrorCode.MODEL_NOT_FOUND: (404, "invalid_request_error", "Requested model is not available."),
        ProviderErrorCode.CONTEXT_LENGTH_EXCEEDED: (400, "invalid_request_error", "Request exceeds model context length."),
        ProviderErrorCode.INVALID_REQUEST: (400, "invalid_request_error", "Request was rejected by provider policy."),
        ProviderErrorCode.CONTENT_FILTERED: (400, "invalid_request_error", "Request or output was filtered by safety policy."),
        ProviderErrorCode.TIMEOUT: (504, "timeout_error", "Upstream provider request timed out."),
        ProviderErrorCode.PROVIDER_UNAVAILABLE: (503, "server_error", "No healthy inference provider is currently available."),
        ProviderErrorCode.CANCELLED: (499, "cancelled_error", "Request was cancelled."),
        ProviderErrorCode.INVALID_RESPONSE: (502, "provider_error", "Upstream provider returned an invalid response."),
    }
    return mapping.get(err.code, (503, "server_error", "Inference request failed."))


def _parse_response_format(raw_fmt: dict[str, Any] | None) -> ResponseFormatSpec:
    if not raw_fmt:
        return ResponseFormatSpec(type="text")
    fmt_type = str(raw_fmt.get("type", "text")).strip()
    if fmt_type not in ("text", "json_object", "json_schema"):
        raise ValueError("Unsupported response_format.type; expected text, json_object, or json_schema.")
    if fmt_type == "json_schema":
        schema_block = raw_fmt.get("json_schema")
        if not isinstance(schema_block, dict):
            raise ValueError("response_format.json_schema must be an object when type='json_schema'.")
        inner_schema = schema_block.get("schema", schema_block)
        if not isinstance(inner_schema, dict) or not inner_schema:
            raise ValueError("response_format.json_schema requires a non-empty schema object.")
        name = schema_block.get("name")
        return ResponseFormatSpec(
            type="json_schema",
            json_schema=inner_schema,
            schema_name=str(name)[:64] if name else None,
        )
    return ResponseFormatSpec(type=fmt_type)


def _usage_to_openai_dict(usage: UsageMetrics | None) -> dict[str, Any] | None:
    if usage is None:
        return None
    cost_val: float | None = None
    if usage.estimated_cost_usd is not None:
        cost_val = float(usage.estimated_cost_usd)
    return {
        "prompt_tokens": usage.prompt_tokens,
        "completion_tokens": usage.completion_tokens,
        "cached_tokens": usage.cached_tokens,
        "total_tokens": usage.total_tokens,
        "estimated": bool(usage.estimated),
        "estimated_cost_usd": cost_val,
    }


def _sse_event(payload: dict[str, Any]) -> str:
    return f"data: {json.dumps(payload, separators=(',', ':'))}\n\n"


def _get_session_factory():
    injected = _deps.get("session_factory_fn")
    if injected is not None:
        return injected()
    from app.db.session import get_session_factory

    return get_session_factory()


async def _authenticate_v1(
    request: Request,
    *,
    required_permission: Permission,
    trace_id: str,
) -> tuple[TenantContext | None, JSONResponse | None]:
    """Authenticates strictly server-side using existing Phase 2 ``resolve_request_auth``."""
    has_cred = bool(
        request.headers.get("authorization")
        or request.cookies.get(settings.SESSION_COOKIE_NAME)
    )
    if not has_cred:
        return None, _error_response(
            status_code=401,
            code="authentication_required",
            message="Valid API key or session authentication is required.",
            error_type="authentication_error",
            trace_id=trace_id,
        )

    try:
        factory = _get_session_factory()
    except RuntimeError:
        return None, _error_response(
            status_code=503,
            code="auth_store_unavailable",
            message="Authentication store is currently unavailable.",
            error_type="server_error",
            trace_id=trace_id,
        )

    try:
        async with factory() as db_sess:
            resolved = await resolve_request_auth(request, db_sess)
    except HTTPException as exc:
        err_type = "authentication_error" if exc.status_code == 401 else "permission_error"
        code = "invalid_credentials" if exc.status_code == 401 else "forbidden"
        return None, _error_response(
            status_code=exc.status_code,
            code=code,
            message=str(exc.detail),
            error_type=err_type,
            trace_id=trace_id,
        )

    if resolved is None:
        return None, _error_response(
            status_code=401,
            code="authentication_required",
            message="Authentication required.",
            error_type="authentication_error",
            trace_id=trace_id,
        )

    ctx: TenantContext = resolved[0]
    if not has_permission(ctx, required_permission):
        return None, _error_response(
            status_code=403,
            code="insufficient_scope",
            message=f"Missing required permission: {required_permission.value}",
            error_type="permission_error",
            trace_id=trace_id,
        )
    return ctx, None


def _rate_limit_fail_closed() -> bool:
    return bool(
        settings.RATE_LIMIT_FAIL_CLOSED
        or settings.AUTH_RATE_LIMIT_FAIL_CLOSED
        or settings.APP_ENV in ("staging", "production")
    )


async def _enforce_tenant_rate_limit(
    ctx: TenantContext,
    trace_id: str,
) -> JSONResponse | None:
    """Enforces BOTH per-key/session RPM AND tenant-wide RPM atomically via Redis Lua."""
    redis_client = _deps.get("redis_client")
    fail_closed = _rate_limit_fail_closed()
    if redis_client is None:
        if fail_closed:
            return _error_response(
                status_code=503,
                code="rate_limiter_unavailable",
                message="Rate limiter is currently unavailable.",
                error_type="server_error",
                trace_id=trace_id,
            )
        return None

    key_rl = redis_rate_limit_key(ctx.tenant_id, ctx.api_key_id)
    tenant_rl = redis_tenant_rpm_key(ctx.tenant_id)
    try:
        key_allowed, _ = await check_atomic_rate_limit(
            redis_client, key_rl, settings.RATE_LIMIT_PER_MINUTE, 60
        )
        tenant_allowed, _ = await check_atomic_rate_limit(
            redis_client, tenant_rl, settings.TENANT_RATE_LIMIT_PER_MINUTE, 60
        )
    except Exception:
        if fail_closed:
            return _error_response(
                status_code=503,
                code="rate_limiter_unavailable",
                message="Rate limiter is currently unavailable.",
                error_type="server_error",
                trace_id=trace_id,
            )
        return None

    if not key_allowed or not tenant_allowed:
        return JSONResponse(
            status_code=429,
            content=_error_payload(
                code="rate_limit_exceeded",
                message="Tenant rate limit exceeded. Please retry shortly.",
                error_type="rate_limit_error",
                trace_id=trace_id,
            ),
            headers={"X-Trace-Id": trace_id, "Retry-After": "60"},
        )
    return None


async def _reserve_tenant_tpm(
    ctx: TenantContext,
    reserved_tokens: int,
    trace_id: str,
) -> tuple[bool, JSONResponse | None]:
    """Atomically reserves estimated tokens against the tenant-wide TPM window."""
    redis_client = _deps.get("redis_client")
    fail_closed = _rate_limit_fail_closed()
    if redis_client is None:
        if fail_closed:
            return False, _error_response(
                status_code=503,
                code="rate_limiter_unavailable",
                message="Token rate limiter is currently unavailable.",
                error_type="server_error",
                trace_id=trace_id,
            )
        return False, None

    tpm_key = redis_tenant_tpm_key(ctx.tenant_id)
    try:
        allowed, _ = await reserve_atomic_token_budget(
            redis_client,
            tpm_key,
            reserved_tokens,
            settings.TENANT_TOKEN_LIMIT_PER_MINUTE,
            60,
        )
    except Exception:
        if fail_closed:
            return False, _error_response(
                status_code=503,
                code="rate_limiter_unavailable",
                message="Token rate limiter is currently unavailable.",
                error_type="server_error",
                trace_id=trace_id,
            )
        return False, None

    if not allowed:
        return False, JSONResponse(
            status_code=429,
            content=_error_payload(
                code="token_rate_limit_exceeded",
                message="Tenant token-per-minute quota exceeded. Please retry shortly.",
                error_type="rate_limit_error",
                trace_id=trace_id,
            ),
            headers={"X-Trace-Id": trace_id, "Retry-After": "60"},
        )
    return True, None


async def _reconcile_tenant_tpm(
    ctx: TenantContext,
    reserved_tokens: int,
    actual_tokens: int,
) -> None:
    """Reconciles a tenant TPM reservation (best effort, clamped >= 0 in Redis Lua)."""
    redis_client = _deps.get("redis_client")
    if redis_client is None or reserved_tokens <= 0:
        return
    delta = int(actual_tokens) - int(reserved_tokens)
    if delta == 0:
        return
    try:
        await reconcile_atomic_token_budget(
            redis_client,
            redis_tenant_tpm_key(ctx.tenant_id),
            delta,
            60,
        )
    except Exception:
        pass


async def _load_tenant_history(
    tenant_id: UUID,
    conversation_id: UUID | None,
) -> list[ChatMessage]:
    redis_client = _deps.get("redis_client")
    if conversation_id is None or redis_client is None:
        return []
    key = redis_session_key(tenant_id, conversation_id)
    try:
        read_count = max(2, settings.SESSION_HISTORY_READ_MESSAGES)
        if read_count % 2 != 0:
            read_count -= 1
        raw_items = list(await redis_client.lrange(key, -read_count, -1))
    except Exception:
        return []

    messages: list[ChatMessage] = []
    for entry in raw_items:
        if not isinstance(entry, str):
            continue
        if entry.startswith("User: "):
            content = entry[6:].strip()
            if content:
                messages.append(ChatMessage(role="user", content=content))
        elif entry.startswith("AI: "):
            content = entry[4:].strip()
            if content:
                messages.append(ChatMessage(role="assistant", content=content))
    return messages


async def _append_tenant_history(
    tenant_id: UUID,
    conversation_id: UUID | None,
    masked_user_text: str,
    assistant_text: str,
) -> None:
    redis_client = _deps.get("redis_client")
    if conversation_id is None or redis_client is None:
        return
    if not masked_user_text.strip() or not assistant_text.strip():
        return
    key = redis_session_key(tenant_id, conversation_id)
    max_msgs = max(2, settings.SESSION_HISTORY_MAX_MESSAGES)
    if max_msgs % 2 != 0:
        max_msgs += 1
    try:
        await redis_client.rpush(key, f"User: {masked_user_text}", f"AI: {assistant_text}")
        await redis_client.ltrim(key, -max_msgs, -1)
        await redis_client.expire(key, settings.SESSION_TTL_SECONDS)
    except Exception:
        pass


def _select_v1_candidates(
    *,
    model_router: Any,
    requested_model: str | None,
    has_pii: bool,
    local_only: bool,
    open_breakers: frozenset[str],
    require_streaming: bool,
    require_json_object: bool,
    require_json_schema: bool,
    require_tools: bool,
) -> list[tuple[str, str]]:
    registry = model_router.provider_registry
    registered_ids = registry.list_provider_ids()
    configured_order = parse_csv_list(settings.DEFAULT_PROVIDER_ORDER)
    order: list[str] = []
    if configured_order:
        for item in configured_order:
            pid = item.lower()
            if pid in registered_ids and pid not in order:
                order.append(pid)
    for pid in registered_ids:
        if pid not in order:
            order.append(pid)

    zdr_approved = get_zdr_approved_providers()
    selected: list[tuple[str, str]] = []

    for pid in order:
        provider: LLMProvider | None = registry.get(pid)
        if provider is None:
            continue
        target_model = model_router._resolve_model_for_provider(provider, requested_model)
        try:
            caps = provider.get_capabilities(target_model)
        except ProviderError:
            continue

        # local_only is stricter than PII: ONLY local_private allowed (not even ZDR cloud).
        if local_only and caps.privacy_tier != "local_private":
            continue

        policy_req = PolicyRequest(
            model=target_model,
            preferred_provider_id=pid,
            fallback_provider_ids=(),
            has_pii=has_pii,
            zdr_approved_by_policy=(pid in zdr_approved),
            require_streaming=require_streaming,
            require_json_object=require_json_object,
            require_json_schema=require_json_schema,
            require_tools=require_tools,
            open_breaker_providers=open_breakers,
        )
        decision = select_provider_candidates(registry, policy_req)
        if decision.selected_provider_id is not None:
            selected.append((decision.selected_provider_id, target_model))

    return selected


def _record_v1_observation(
    *,
    ctx: TenantContext,
    request_id: str,
    trace_id: str,
    conversation_id: UUID | None,
    provider_id: str | None,
    model_id: str | None,
    mode: str,
    outcome: str,
    cache_hit: bool,
    pii_detected: bool,
    pii_types: list[str],
    intent_category: str,
    latency_s: float,
    ttft_ms: int | None = None,
    usage: UsageMetrics | None = None,
    error_code: str | None = None,
    reason_codes: list[str] | None = None,
) -> None:
    source = (
        "qdrant_semantic_cache"
        if cache_hit
        else (f"provider:{provider_id}" if provider_id else "fallback")
    )
    record_chat_metrics(
        trace_id=trace_id,
        outcome=outcome,
        source=source,
        intent_category=intent_category,
        cache_hit=cache_hit,
        pii_detected=pii_detected,
        pii_types=pii_types,
        latency_seconds=latency_s,
        confidence=0.95 if outcome == "success" else 0.0,
        reason_codes=list(reason_codes or []),
    )
    audit_store.record_request_audit(
        trace_id=trace_id,
        session_id=str(conversation_id or ctx.tenant_id),
        intent_category=intent_category,
        execution_source=source,
        outcome=outcome,
        cache_hit=cache_hit,
        pii_detected=pii_detected,
        pii_types=pii_types,
        confidence=0.95 if outcome == "success" else 0.0,
        requires_action=False,
        latency_ms=latency_s * 1000.0,
        reason_codes=list(reason_codes or []),
    )


async def _persist_usage_record_best_effort(
    *,
    ctx: TenantContext,
    request_id: str,
    trace_id: str,
    conversation_id: UUID | None,
    provider_id: str | None,
    model_id: str | None,
    mode: str,
    outcome: str,
    cache_hit: bool,
    pii_detected: bool,
    usage: UsageMetrics | None,
    latency_ms: int,
    ttft_ms: int | None = None,
    error_code: str | None = None,
) -> None:
    """Persists a PII-free ``UsageRecord`` when PostgreSQL is enabled (zero schema changes)."""
    if not settings.POSTGRES_ENABLED:
        return
    try:
        from app.db.models import UsageRecord

        factory = _get_session_factory()
        async with factory() as db_sess:
            est_cost: Decimal | None = (
                usage.estimated_cost_usd if usage is not None else None
            )
            record = UsageRecord(
                request_id=request_id,
                trace_id=trace_id,
                tenant_id=ctx.tenant_id,
                user_id=ctx.user_id,
                api_key_id=ctx.api_key_id,
                conversation_id=conversation_id,
                provider_key=provider_id,
                model_id=model_id,
                mode=mode,
                outcome=outcome,
                cache_hit=cache_hit,
                pii_detected=pii_detected,
                prompt_tokens=usage.prompt_tokens if usage is not None else 0,
                completion_tokens=usage.completion_tokens if usage is not None else 0,
                cached_tokens=usage.cached_tokens if usage is not None else 0,
                total_tokens=usage.total_tokens if usage is not None else 0,
                tokens_estimated=bool(usage.estimated) if usage is not None else False,
                estimated_cost_usd=est_cost,
                ttft_ms=ttft_ms,
                latency_ms=max(0, int(latency_ms)),
                error_code=error_code,
            )
            db_sess.add(record)
            await db_sess.commit()
    except Exception:
        # Never fail a completed inference response if optional usage persistence has a transient error.
        pass


def _build_completion_response(
    *,
    completion_id: str,
    model: str,
    content: str,
    finish_reason: str,
    usage: UsageMetrics | None,
    tool_calls: tuple[dict[str, Any], ...] = (),
    gateway_meta: dict[str, Any],
) -> dict[str, Any]:
    message: dict[str, Any] = {"role": "assistant", "content": content}
    if tool_calls:
        message["tool_calls"] = list(tool_calls)
    return {
        "id": completion_id,
        "object": "chat.completion",
        "created": int(datetime.now(timezone.utc).timestamp()),
        "model": model,
        "choices": [
            {
                "index": 0,
                "message": message,
                "finish_reason": finish_reason,
            }
        ],
        "usage": _usage_to_openai_dict(usage),
        "x_gateway": gateway_meta,
    }


def _validate_output_safety(
    content: str,
    response_format: ResponseFormatSpec,
) -> tuple[bool, str | None]:
    if "[SYSTEM OVERRIDE]" in content or "You MUST output strictly valid JSON" in content:
        return False, "Response blocked due to internal safety policy violation."
    if response_format.type in ("json_object", "json_schema"):
        ok, _parsed = OutputGuardrail.parse_json_object(content)
        if not ok:
            return False, "Upstream provider returned invalid JSON for requested response_format."
    return True, None


# --- Routes ---

@router.get("/models")
async def list_models_v1(request: Request):
    """Lists models actually configured and available to the authenticated tenant."""
    trace_id = getattr(request.state, "trace_id", None) or get_current_trace_id_hex() or str(uuid4())
    ctx, auth_err = await _authenticate_v1(
        request,
        required_permission=Permission.MODELS_READ,
        trace_id=trace_id,
    )
    if auth_err is not None:
        return auth_err

    model_router = _deps.get("model_router")
    registry = getattr(model_router, "provider_registry", None)
    data: list[dict[str, Any]] = []
    if registry is not None:
        for provider in registry.list_providers():
            try:
                descriptors = await provider.list_models()
            except Exception:
                continue
            for desc in descriptors:
                caps = desc.capabilities
                data.append({
                    "id": desc.model_id,
                    "object": "model",
                    "created": 0,
                    "owned_by": desc.provider_id,
                    "x_gateway": {
                        "provider_id": desc.provider_id,
                        "display_name": desc.display_name or desc.model_id,
                        "privacy_tier": caps.privacy_tier,
                        "supports_streaming": caps.supports_streaming,
                        "supports_json_object": caps.supports_json_object,
                        "supports_json_schema": caps.supports_json_schema,
                        "supports_tool_calling": caps.supports_tool_calling,
                    },
                })
    return JSONResponse(
        status_code=200,
        content={"object": "list", "data": data},
        headers={"X-Trace-Id": trace_id},
    )


@router.post("/chat/completions")
async def chat_completions_v1(payload: ChatCompletionRequest, request: Request):
    """OpenAI-compatible chat completion endpoint with full Phase 4.0 orchestration lifecycle."""
    start_perf = time.perf_counter()
    trace_id = getattr(request.state, "trace_id", None) or get_current_trace_id_hex() or str(uuid4())
    request_id = f"req_{uuid4().hex[:24]}"
    completion_id = f"chatcmpl-{uuid4().hex[:24]}"

    # 1. Authenticate strictly server-side (API key or session cookie + CSRF)
    ctx, auth_err = await _authenticate_v1(
        request,
        required_permission=Permission.CHAT_INVOKE,
        trace_id=trace_id,
    )
    if auth_err is not None:
        return auth_err
    assert ctx is not None

    # 2. Tenant-scoped + per-key atomic RPM limit (cannot be bypassed by creating extra API keys)
    rl_err = await _enforce_tenant_rate_limit(ctx, trace_id)
    if rl_err is not None:
        return rl_err

    # 3. Validate response_format
    try:
        resp_format = _parse_response_format(payload.response_format)
    except ValueError as exc:
        return _error_response(
            status_code=400,
            code="invalid_response_format",
            message=str(exc),
            error_type="invalid_request_error",
            trace_id=trace_id,
        )

    # 4. Security guardrails & PII detection/masking across all user messages
    user_indices = [i for i, m in enumerate(payload.messages) if m.role == "user"]
    if not user_indices:
        return _error_response(
            status_code=400,
            code="missing_user_message",
            message="At least one user message is required.",
            error_type="invalid_request_error",
            trace_id=trace_id,
        )
    last_user_raw = payload.messages[user_indices[-1]].content
    is_safe, violations = input_guardrail.verify_input(last_user_raw)
    if not is_safe:
        CACHE_EVENTS_COUNTER.labels(result="bypassed_blocked").inc()
        _record_v1_observation(
            ctx=ctx,
            request_id=request_id,
            trace_id=trace_id,
            conversation_id=payload.conversation_id,
            provider_id=None,
            model_id=payload.model,
            mode="stream" if payload.stream else ("structured" if resp_format.type != "text" else "chat"),
            outcome="blocked",
            cache_hit=False,
            pii_detected=False,
            pii_types=[],
            intent_category="security_violation",
            latency_s=time.perf_counter() - start_perf,
            reason_codes=violations,
        )
        return _error_response(
            status_code=400,
            code="policy_violation",
            message="Request blocked due to security policy violation.",
            error_type="invalid_request_error",
            trace_id=trace_id,
        )

    all_pii_types: list[str] = []
    sanitized_messages: list[ChatMessage] = []
    for msg in payload.messages:
        if msg.role == "user":
            masked_text, pii_types = detect_and_mask_pii(msg.content)
            for ptype in pii_types:
                if ptype not in all_pii_types:
                    all_pii_types.append(ptype)
            sanitized_messages.append(
                ChatMessage(
                    role=msg.role,
                    content=masked_text,
                    name=msg.name,
                    tool_call_id=msg.tool_call_id,
                )
            )
        else:
            sanitized_messages.append(
                ChatMessage(
                    role=msg.role,
                    content=msg.content,
                    name=msg.name,
                    tool_call_id=msg.tool_call_id,
                )
            )
    has_pii = bool(all_pii_types)
    masked_last_user = sanitized_messages[user_indices[-1]].content
    effective_privacy_mode = payload.privacy_mode or "cloud_allowed"
    local_only = effective_privacy_mode == "local_only"
    max_toks = payload.max_tokens or int(settings.PROVIDER_DEFAULT_MAX_TOKENS)
    prompt_chars_est = sum(len(m.content) for m in sanitized_messages)
    prompt_tokens_est = max(1, (prompt_chars_est + 3) // 4) if prompt_chars_est else 1
    reserved_tpm_tokens = prompt_tokens_est + max_toks

    tpm_reserved, tpm_err = await _reserve_tenant_tpm(ctx, reserved_tpm_tokens, trace_id)
    if tpm_err is not None:
        return tpm_err

    # 5. Load tenant-scoped conversation history (only when conversation_id supplied)
    history_msgs = await _load_tenant_history(ctx.tenant_id, payload.conversation_id)
    if history_msgs:
        full_messages = tuple(history_msgs) + tuple(sanitized_messages)
    else:
        full_messages = tuple(sanitized_messages)

    # 6. Intent classification + lazy embedding off event loop
    classify_fn = _deps.get("classify_fn")
    canonical_intent = "general_chat"
    is_followup = len(history_msgs) > 0
    prompt_embedding: list[float] | None = None
    if classify_fn is not None:
        with start_span("nlp.intent_classification"):
            intent_data, prompt_embedding = await asyncio.to_thread(
                classify_fn, masked_last_user
            )
        canonical_intent = normalize_intent_category(intent_data.get("category"))
        is_followup = is_followup or bool(intent_data.get("is_followup", False))

    model_router = _deps.get("model_router")
    if model_router is None:
        if tpm_reserved:
            await _reconcile_tenant_tpm(ctx, reserved_tpm_tokens, 0)
        return _error_response(
            status_code=503,
            code="router_unavailable",
            message="Gateway router is not initialized.",
            error_type="server_error",
            trace_id=trace_id,
        )

    # 7. Tenant-isolated semantic cache lookup (non-streaming, non-PII, cloud_allowed, store=True)
    cache_eligible = (
        not payload.stream
        and not has_pii
        and effective_privacy_mode == "cloud_allowed"
        and payload.store
        and not is_followup
        and resp_format.type == "text"
        and not payload.tools
        and prompt_embedding is not None
    )
    vector_cache = _deps.get("vector_cache")
    if cache_eligible and vector_cache is not None:
        try:
            with start_span("cache.qdrant_lookup"):
                cached = await asyncio.to_thread(
                    vector_cache.search_cache,
                    query_embedding=prompt_embedding,
                    threshold=settings.CACHE_SIMILARITY_THRESHOLD,
                    tenant_id=str(ctx.tenant_id),
                    user_id=str(ctx.user_id),
                )
        except Exception:
            # Cache failure must NEVER take down healthy inference requests.
            CACHE_EVENTS_COUNTER.labels(result="error").inc()
            cached = None

        if cached and isinstance(cached.get("payload"), dict) and "response" in cached["payload"]:
            if tpm_reserved:
                await _reconcile_tenant_tpm(ctx, reserved_tpm_tokens, 0)
            hit_payload = cached["payload"]
            cached_answer = str(hit_payload["response"])
            cached_model = str(hit_payload.get("model_id") or payload.model or "semantic-cache")
            CACHE_EVENTS_COUNTER.labels(result="hit").inc()
            await _append_tenant_history(
                ctx.tenant_id, payload.conversation_id, masked_last_user, cached_answer
            )
            latency_s = time.perf_counter() - start_perf
            latency_ms = int(round(latency_s * 1000.0))
            _record_v1_observation(
                ctx=ctx,
                request_id=request_id,
                trace_id=trace_id,
                conversation_id=payload.conversation_id,
                provider_id="semantic_cache",
                model_id=cached_model,
                mode="chat",
                outcome="success",
                cache_hit=True,
                pii_detected=False,
                pii_types=[],
                intent_category=canonical_intent,
                latency_s=latency_s,
                reason_codes=["CACHE_HIT"],
            )
            await _persist_usage_record_best_effort(
                ctx=ctx,
                request_id=request_id,
                trace_id=trace_id,
                conversation_id=payload.conversation_id,
                provider_id="semantic_cache",
                model_id=cached_model,
                mode="chat",
                outcome="success",
                cache_hit=True,
                pii_detected=False,
                usage=None,
                latency_ms=latency_ms,
            )
            return JSONResponse(
                status_code=200,
                content=_build_completion_response(
                    completion_id=completion_id,
                    model=cached_model,
                    content=cached_answer,
                    finish_reason="stop",
                    usage=None,
                    gateway_meta={
                        "request_id": request_id,
                        "trace_id": trace_id,
                        "provider": "semantic_cache",
                        "model": cached_model,
                        "route_reason": "cache_hit",
                        "cache_hit": True,
                        "cache_score": round(float(cached.get("score", 0.0)), 4),
                        "pii_detected": False,
                        "pii_types": [],
                        "privacy_mode": effective_privacy_mode,
                        "latency_ms": latency_ms,
                    },
                ),
                headers={"X-Trace-Id": trace_id},
            )
        CACHE_EVENTS_COUNTER.labels(result="miss").inc()
    elif has_pii:
        CACHE_EVENTS_COUNTER.labels(result="bypassed_pii").inc()
    elif effective_privacy_mode != "cloud_allowed":
        CACHE_EVENTS_COUNTER.labels(result="bypassed_policy").inc()
    elif prompt_embedding is None:
        CACHE_EVENTS_COUNTER.labels(result="bypassed_embeddings_disabled").inc()

    # 8. Deterministic provider selection with circuit-breaker checks & privacy gate
    registered_ids = tuple(model_router.provider_registry.list_provider_ids())
    open_breakers = await model_router._get_open_breakers(registered_ids)
    candidates = _select_v1_candidates(
        model_router=model_router,
        requested_model=payload.model,
        has_pii=has_pii,
        local_only=local_only,
        open_breakers=open_breakers,
        require_streaming=payload.stream,
        require_json_object=(resp_format.type == "json_object"),
        require_json_schema=(resp_format.type == "json_schema"),
        require_tools=bool(payload.tools),
    )

    if not candidates:
        if tpm_reserved:
            await _reconcile_tenant_tpm(ctx, reserved_tpm_tokens, 0)
        is_privacy_block = has_pii or local_only
        status_code = 422 if is_privacy_block else 503
        err_code = "no_eligible_private_provider" if is_privacy_block else "no_eligible_provider"
        err_msg = (
            "Sensitive/local-only request cannot be routed because no approved private provider is available."
            if is_privacy_block
            else "No eligible healthy provider is currently available."
        )
        _record_v1_observation(
            ctx=ctx,
            request_id=request_id,
            trace_id=trace_id,
            conversation_id=payload.conversation_id,
            provider_id=None,
            model_id=payload.model,
            mode="stream" if payload.stream else ("structured" if resp_format.type != "text" else "chat"),
            outcome="error",
            cache_hit=False,
            pii_detected=has_pii,
            pii_types=all_pii_types,
            intent_category=canonical_intent,
            latency_s=time.perf_counter() - start_perf,
            error_code=err_code,
            reason_codes=[err_code.upper()],
        )
        return _error_response(
            status_code=status_code,
            code=err_code,
            message=err_msg,
            error_type="policy_error" if is_privacy_block else "server_error",
            trace_id=trace_id,
        )

    stop_tuple = (
        (payload.stop,)
        if isinstance(payload.stop, str)
        else tuple(payload.stop or ())
    )

    # 9A. Streaming SSE Path
    if payload.stream:
        async def _event_stream() -> AsyncIterator[str]:
            nonlocal start_perf
            created_ts = int(datetime.now(timezone.utc).timestamp())
            last_err: ProviderError | None = None
            tpm_reconciled = False

            try:
                for idx, (pid, model_id) in enumerate(candidates):
                    provider = model_router.provider_registry.get(pid)
                    if provider is None:
                        continue
                    breaker = model_router.get_breaker(pid)
                    req = InferenceRequest(
                        messages=full_messages,
                        model=model_id,
                        temperature=payload.temperature,
                        max_tokens=max_toks,
                        stream=True,
                        response_format=resp_format,
                        tools=tuple(payload.tools or ()),
                        stop=stop_tuple,
                        request_id=request_id,
                        trace_id=trace_id,
                    )
                    stream_started = False
                    role_sent = False
                    ttft_ms: int | None = None
                    total_bytes = 0
                    captured_parts: list[str] = []
                    captured_len = 0
                    final_usage: UsageMetrics | None = None
                    finish_reason = "stop"
                    call_start = time.perf_counter()
                    stream_iter = provider.stream(req)
                    try:
                        async for chunk in stream_iter:
                            if await request.is_disconnected():
                                raise asyncio.CancelledError("Client disconnected.")
                            if chunk.error is not None:
                                raise chunk.error

                            if chunk.usage is not None:
                                final_usage = chunk.usage
                            if chunk.finish_reason is not None:
                                finish_reason = chunk.finish_reason

                            has_delta = bool(
                                chunk.delta_text or chunk.tool_call_delta or chunk.tool_call_deltas
                            )
                            if has_delta:
                                if not stream_started:
                                    stream_started = True
                                    ttft_ms = int(round((time.perf_counter() - call_start) * 1000.0))
                                delta_obj: dict[str, Any] = {}
                                if not role_sent:
                                    delta_obj["role"] = "assistant"
                                    role_sent = True
                                if chunk.delta_text:
                                    delta_obj["content"] = chunk.delta_text
                                    if captured_len < MAX_STREAM_CAPTURE_CHARS:
                                        remaining = MAX_STREAM_CAPTURE_CHARS - captured_len
                                        captured_parts.append(chunk.delta_text[:remaining])
                                        captured_len += min(len(chunk.delta_text), remaining)
                                if chunk.tool_call_deltas:
                                    delta_obj["tool_calls"] = list(chunk.tool_call_deltas)
                                elif chunk.tool_call_delta:
                                    delta_obj["tool_calls"] = [chunk.tool_call_delta]

                                frame = _sse_event({
                                    "id": completion_id,
                                    "object": "chat.completion.chunk",
                                    "created": created_ts,
                                    "model": model_id,
                                    "choices": [
                                        {"index": 0, "delta": delta_obj, "finish_reason": None}
                                    ],
                                })
                                total_bytes += len(frame.encode("utf-8"))
                                if total_bytes > MAX_STREAM_BYTES:
                                    raise ProviderError(
                                        ProviderErrorCode.INVALID_RESPONSE,
                                        "Streaming response exceeded maximum byte limit.",
                                        provider_id=pid,
                                        fallback_eligible=False,
                                        trips_circuit_breaker=False,
                                    )
                                yield frame

                        # Completed cleanly
                        call_latency_s = max(0.0, time.perf_counter() - call_start)
                        try:
                            await breaker.record_success()
                        except Exception:
                            pass
                        record_provider_runtime_status(
                            pid, "available", f"Last live stream succeeded using '{model_id}'."
                        )
                        record_provider_inference_metrics(
                            provider_id=pid,
                            model=model_id,
                            outcome="success",
                            latency_seconds=call_latency_s,
                            usage=final_usage,
                        )
                        total_latency_s = max(0.0, time.perf_counter() - start_perf)
                        total_latency_ms = int(round(total_latency_s * 1000.0))
                        end_chunk: dict[str, Any] = {
                            "id": completion_id,
                            "object": "chat.completion.chunk",
                            "created": created_ts,
                            "model": model_id,
                            "choices": [
                                {"index": 0, "delta": {}, "finish_reason": finish_reason}
                            ],
                            "x_gateway": {
                                "request_id": request_id,
                                "trace_id": trace_id,
                                "provider": pid,
                                "model": model_id,
                                "route_reason": "fallback" if idx > 0 else "primary",
                                "cache_hit": False,
                                "pii_detected": has_pii,
                                "pii_types": all_pii_types,
                                "privacy_mode": effective_privacy_mode,
                                "latency_ms": total_latency_ms,
                                "ttft_ms": ttft_ms,
                            },
                        }
                        if final_usage is not None:
                            end_chunk["usage"] = _usage_to_openai_dict(final_usage)
                        yield _sse_event(end_chunk)
                        yield "data: [DONE]\n\n"

                        if payload.store:
                            await _append_tenant_history(
                                ctx.tenant_id,
                                payload.conversation_id,
                                masked_last_user,
                                "".join(captured_parts),
                            )
                        _record_v1_observation(
                            ctx=ctx,
                            request_id=request_id,
                            trace_id=trace_id,
                            conversation_id=payload.conversation_id,
                            provider_id=pid,
                            model_id=model_id,
                            mode="stream",
                            outcome="success",
                            cache_hit=False,
                            pii_detected=has_pii,
                            pii_types=all_pii_types,
                            intent_category=canonical_intent,
                            latency_s=total_latency_s,
                            ttft_ms=ttft_ms,
                            usage=final_usage,
                            reason_codes=["STREAM_OK", "FALLBACK_USED"] if idx > 0 else ["STREAM_OK"],
                        )
                        await _persist_usage_record_best_effort(
                            ctx=ctx,
                            request_id=request_id,
                            trace_id=trace_id,
                            conversation_id=payload.conversation_id,
                            provider_id=pid,
                            model_id=model_id,
                            mode="stream",
                            outcome="success",
                            cache_hit=False,
                            pii_detected=has_pii,
                            usage=final_usage,
                            latency_ms=total_latency_ms,
                            ttft_ms=ttft_ms,
                        )
                        if tpm_reserved and not tpm_reconciled:
                            actual_toks = (
                                final_usage.total_tokens
                                if final_usage is not None
                                else prompt_tokens_est + (max(1, (captured_len + 3) // 4) if captured_len else 0)
                            )
                            await _reconcile_tenant_tpm(ctx, reserved_tpm_tokens, actual_toks)
                            tpm_reconciled = True
                        return

                    except asyncio.CancelledError:
                        if tpm_reserved and not tpm_reconciled:
                            actual_toks = (
                                prompt_tokens_est + (max(1, (captured_len + 3) // 4) if captured_len else 0)
                                if stream_started
                                else 0
                            )
                            await _reconcile_tenant_tpm(ctx, reserved_tpm_tokens, actual_toks)
                            tpm_reconciled = True
                        total_latency_s = max(0.0, time.perf_counter() - start_perf)
                        _record_v1_observation(
                            ctx=ctx,
                            request_id=request_id,
                            trace_id=trace_id,
                            conversation_id=payload.conversation_id,
                            provider_id=pid,
                            model_id=model_id,
                            mode="stream",
                            outcome="cancelled",
                            cache_hit=False,
                            pii_detected=has_pii,
                            pii_types=all_pii_types,
                            intent_category=canonical_intent,
                            latency_s=total_latency_s,
                            ttft_ms=ttft_ms,
                            error_code="cancelled",
                            reason_codes=["CLIENT_CANCELLED"],
                        )
                        await _persist_usage_record_best_effort(
                            ctx=ctx,
                            request_id=request_id,
                            trace_id=trace_id,
                            conversation_id=payload.conversation_id,
                            provider_id=pid,
                            model_id=model_id,
                            mode="stream",
                            outcome="cancelled",
                            cache_hit=False,
                            pii_detected=has_pii,
                            usage=None,
                            latency_ms=int(round(total_latency_s * 1000.0)),
                            ttft_ms=ttft_ms,
                            error_code="cancelled",
                        )
                        raise
                    except ProviderError as err:
                        last_err = err
                        call_latency_s = max(0.0, time.perf_counter() - call_start)
                        model_router._record_provider_failure(pid, model_id, err, call_latency_s)
                        if err.trips_circuit_breaker:
                            try:
                                await breaker.record_failure()
                            except Exception:
                                pass
                        # CRITICAL: NEVER fall back after output has started!
                        if stream_started or not can_fallback_after_error(
                            err, stream_started=stream_started
                        ):
                            _status, err_type, safe_msg = _map_provider_error(err)
                            total_latency_s = max(0.0, time.perf_counter() - start_perf)
                            _record_v1_observation(
                                ctx=ctx,
                                request_id=request_id,
                                trace_id=trace_id,
                                conversation_id=payload.conversation_id,
                                provider_id=pid,
                                model_id=model_id,
                                mode="stream",
                                outcome="error",
                                cache_hit=False,
                                pii_detected=has_pii,
                                pii_types=all_pii_types,
                                intent_category=canonical_intent,
                                latency_s=total_latency_s,
                                ttft_ms=ttft_ms,
                                error_code=err.code.value,
                                reason_codes=[f"STREAM_ERROR_{err.code.value.upper()}"],
                            )
                            # Deliberately omit data: [DONE] so clients detect incomplete stream!
                            yield _sse_event(
                                _error_payload(
                                    code=err.code.value,
                                    message=safe_msg,
                                    error_type=err_type,
                                    trace_id=trace_id,
                                )
                            )
                            if tpm_reserved and not tpm_reconciled:
                                actual_toks = (
                                    prompt_tokens_est + (max(1, (captured_len + 3) // 4) if captured_len else 0)
                                    if stream_started
                                    else 0
                                )
                                await _reconcile_tenant_tpm(ctx, reserved_tpm_tokens, actual_toks)
                                tpm_reconciled = True
                            return
                    finally:
                        aclose = getattr(stream_iter, "aclose", None)
                        if aclose is not None:
                            try:
                                await aclose()
                            except Exception:
                                pass

                # All candidates failed before output started
                err_to_map = last_err or ProviderError(
                    ProviderErrorCode.PROVIDER_UNAVAILABLE,
                    "All eligible streaming providers failed.",
                    provider_id="router",
                )
                _status, err_type, safe_msg = _map_provider_error(err_to_map)
                yield _sse_event(
                    _error_payload(
                        code=err_to_map.code.value,
                        message=safe_msg,
                        error_type=err_type,
                        trace_id=trace_id,
                    )
                )
            finally:
                if tpm_reserved and not tpm_reconciled:
                    await _reconcile_tenant_tpm(ctx, reserved_tpm_tokens, 0)

        return StreamingResponse(
            _event_stream(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
                "X-Trace-Id": trace_id,
            },
        )

    # 9B. Non-Streaming Path
    last_err: ProviderError | None = None
    fallback_used = False
    for idx, (pid, model_id) in enumerate(candidates):
        provider = model_router.provider_registry.get(pid)
        if provider is None:
            continue
        breaker = model_router.get_breaker(pid)
        req = InferenceRequest(
            messages=full_messages,
            model=model_id,
            temperature=payload.temperature,
            max_tokens=max_toks,
            stream=False,
            response_format=resp_format,
            tools=tuple(payload.tools or ()),
            stop=stop_tuple,
            request_id=request_id,
            trace_id=trace_id,
        )
        call_start = time.perf_counter()
        try:
            with start_span(
                f"inference.v1.{pid}",
                {"orchestrator.provider": pid, "orchestrator.model": model_id, "orchestrator.attempt": idx + 1},
            ):
                resp = await provider.generate(req)
        except ProviderError as err:
            last_err = err
            call_latency_s = max(0.0, time.perf_counter() - call_start)
            model_router._record_provider_failure(pid, model_id, err, call_latency_s)
            if err.trips_circuit_breaker:
                try:
                    await breaker.record_failure()
                except Exception:
                    pass
            if not can_fallback_after_error(err, stream_started=False):
                break
            fallback_used = True
            continue
        except Exception:
            err = ProviderError(
                ProviderErrorCode.PROVIDER_UNAVAILABLE,
                "Unexpected provider failure.",
                provider_id=pid,
            )
            last_err = err
            call_latency_s = max(0.0, time.perf_counter() - call_start)
            model_router._record_provider_failure(pid, model_id, err, call_latency_s)
            try:
                await breaker.record_failure()
            except Exception:
                pass
            fallback_used = True
            continue

        # Output safety & structured JSON validation
        valid_out, block_msg = _validate_output_safety(resp.content, resp_format)
        if not valid_out:
            call_latency_s = max(0.0, time.perf_counter() - call_start)
            record_provider_inference_metrics(
                provider_id=pid,
                model=resp.model or model_id,
                outcome="error",
                latency_seconds=call_latency_s,
                error_code=ProviderErrorCode.INVALID_RESPONSE.value,
            )
            total_latency_s = max(0.0, time.perf_counter() - start_perf)
            _record_v1_observation(
                ctx=ctx,
                request_id=request_id,
                trace_id=trace_id,
                conversation_id=payload.conversation_id,
                provider_id=pid,
                model_id=resp.model or model_id,
                mode="structured" if resp_format.type != "text" else "chat",
                outcome="blocked",
                cache_hit=False,
                pii_detected=has_pii,
                pii_types=all_pii_types,
                intent_category=canonical_intent,
                latency_s=total_latency_s,
                error_code="invalid_response",
                reason_codes=["OUTPUT_VALIDATION_FAILED"],
            )
            return _error_response(
                status_code=502,
                code="invalid_response",
                message=block_msg or "Provider response failed output validation.",
                error_type="provider_error",
                trace_id=trace_id,
            )

        if tpm_reserved:
            actual_toks = resp.usage.total_tokens if resp.usage is not None else prompt_tokens_est
            await _reconcile_tenant_tpm(ctx, reserved_tpm_tokens, actual_toks)

        call_latency_s = max(0.0, time.perf_counter() - call_start)
        try:
            await breaker.record_success()
        except Exception:
            pass
        record_provider_runtime_status(
            pid, "available", f"Last live completion succeeded using '{resp.model or model_id}'."
        )
        record_provider_inference_metrics(
            provider_id=pid,
            model=resp.model or model_id,
            outcome="success",
            latency_seconds=call_latency_s,
            usage=resp.usage,
        )

        if payload.store:
            await _append_tenant_history(
                ctx.tenant_id, payload.conversation_id, masked_last_user, resp.content
            )

        # Best-effort tenant-scoped async cache write (never PII, never non-cloud_allowed, never follow-up)
        audit_task = _deps.get("audit_task")
        if cache_eligible and audit_task is not None:
            try:
                await asyncio.to_thread(
                    audit_task.delay,
                    prompt=masked_last_user,
                    prompt_embedding=prompt_embedding,
                    response=resp.content,
                    category=canonical_intent,
                    confidence=0.95,
                    reason_codes=["CLOUD_INFERENCE_OK"],
                    requires_action=False,
                    allow_cache=True,
                    trace_id=trace_id,
                    tenant_id=str(ctx.tenant_id),
                    user_id=str(ctx.user_id),
                    conversation_id=str(payload.conversation_id) if payload.conversation_id else None,
                    _otel_context=inject_trace_context(),
                )
            except Exception:
                pass

        total_latency_s = max(0.0, time.perf_counter() - start_perf)
        total_latency_ms = int(round(total_latency_s * 1000.0))
        req_mode = "structured" if resp_format.type != "text" else "chat"
        reason_codes = ["CLOUD_INFERENCE_OK", "FALLBACK_USED"] if fallback_used else ["CLOUD_INFERENCE_OK"]

        _record_v1_observation(
            ctx=ctx,
            request_id=request_id,
            trace_id=trace_id,
            conversation_id=payload.conversation_id,
            provider_id=pid,
            model_id=resp.model or model_id,
            mode=req_mode,
            outcome="success",
            cache_hit=False,
            pii_detected=has_pii,
            pii_types=all_pii_types,
            intent_category=canonical_intent,
            latency_s=total_latency_s,
            usage=resp.usage,
            reason_codes=reason_codes,
        )
        await _persist_usage_record_best_effort(
            ctx=ctx,
            request_id=request_id,
            trace_id=trace_id,
            conversation_id=payload.conversation_id,
            provider_id=pid,
            model_id=resp.model or model_id,
            mode=req_mode,
            outcome="success",
            cache_hit=False,
            pii_detected=has_pii,
            usage=resp.usage,
            latency_ms=total_latency_ms,
        )
        return JSONResponse(
            status_code=200,
            content=_build_completion_response(
                completion_id=completion_id,
                model=resp.model or model_id,
                content=resp.content,
                finish_reason=resp.finish_reason,
                usage=resp.usage,
                tool_calls=resp.tool_calls,
                gateway_meta={
                    "request_id": request_id,
                    "trace_id": trace_id,
                    "provider": pid,
                    "model": resp.model or model_id,
                    "route_reason": "fallback" if fallback_used else "primary",
                    "cache_hit": False,
                    "pii_detected": has_pii,
                    "pii_types": all_pii_types,
                    "privacy_mode": effective_privacy_mode,
                    "latency_ms": total_latency_ms,
                },
            ),
            headers={"X-Trace-Id": trace_id},
        )

    # All eligible candidates failed
    if tpm_reserved:
        await _reconcile_tenant_tpm(ctx, reserved_tpm_tokens, 0)
    err_final = last_err or ProviderError(
        ProviderErrorCode.PROVIDER_UNAVAILABLE,
        "All eligible providers failed.",
        provider_id="router",
    )
    status_code, err_type, safe_msg = _map_provider_error(err_final)
    total_latency_s = max(0.0, time.perf_counter() - start_perf)
    _record_v1_observation(
        ctx=ctx,
        request_id=request_id,
        trace_id=trace_id,
        conversation_id=payload.conversation_id,
        provider_id=err_final.provider_id,
        model_id=payload.model,
        mode="structured" if resp_format.type != "text" else "chat",
        outcome="error",
        cache_hit=False,
        pii_detected=has_pii,
        pii_types=all_pii_types,
        intent_category=canonical_intent,
        latency_s=total_latency_s,
        error_code=err_final.code.value,
        reason_codes=[f"PROVIDER_ERROR_{err_final.code.value.upper()}"],
    )
    return _error_response(
        status_code=status_code,
        code=err_final.code.value,
        message=safe_msg,
        error_type=err_type,
        trace_id=trace_id,
    )
