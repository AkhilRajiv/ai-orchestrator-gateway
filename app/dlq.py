import hashlib
import hmac
import json
import re
import time
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple
from uuid import uuid4

from fastapi import APIRouter, Depends, Header, HTTPException, Query, Request
from pydantic import BaseModel

from app.config import settings
from app.database import audit_store
from app.metrics import DLQ_SIZE_GAUGE

_SAFE_DLQ_METHODS = frozenset({"GET", "HEAD", "OPTIONS"})


def verify_admin_access(x_api_key: Optional[str] = Header(default=None)) -> None:
    """
    Synchronous X-API-Key verifier (retained for backward compatibility).
    When ADMIN_API_KEY is configured, enforces constant-time X-API-Key authentication.
    In staging/production, fails closed (503) if ADMIN_API_KEY is unset.
    """
    expected = settings.ADMIN_API_KEY.strip()
    if not expected:
        if settings.APP_ENV in ("staging", "production"):
            raise HTTPException(
                status_code=503,
                detail="Administrative DLQ access is disabled until ADMIN_API_KEY is configured.",
            )
        return
    if not x_api_key or not hmac.compare_digest(x_api_key, expected):
        raise HTTPException(
            status_code=401,
            detail="Missing or invalid X-API-Key for administrative DLQ endpoint.",
        )


async def verify_dlq_access(
    request: Request,
    x_api_key: Optional[str] = Header(default=None),
) -> None:
    """Protects administrative DLQ endpoints with X-API-Key OR session RBAC + CSRF.

    - Always validates credentials if ANY auth header/cookie is supplied (even in dev/test).
    - In ``staging``/``production`` (or when ``DLQ_REQUIRE_AUTH=true``), fails closed and requires:
      1. Constant-time ``X-API-Key`` matching ``ADMIN_API_KEY``, OR
      2. Valid session cookie (enforcing Origin + CSRF on mutations) or Bearer API key
         with ``Permission.PLATFORM_ADMIN`` (plus ``admin:write`` scope for API-key mutations).
    - Only in ``development``/``test`` with ``DLQ_REQUIRE_AUTH=false``, ``ADMIN_API_KEY`` empty,
      and no credentials supplied is local access permitted.
    """
    require_auth = bool(
        settings.DLQ_REQUIRE_AUTH
        or settings.APP_ENV in ("staging", "production")
    )
    expected_key = settings.ADMIN_API_KEY.strip()
    is_mutation = request.method.upper() not in _SAFE_DLQ_METHODS

    if x_api_key is not None:
        if expected_key and hmac.compare_digest(x_api_key, expected_key):
            return
        raise HTTPException(
            status_code=401,
            detail="Missing or invalid X-API-Key for administrative DLQ endpoint.",
        )

    has_auth_cred = bool(
        request.headers.get("authorization")
        or request.cookies.get(settings.SESSION_COOKIE_NAME)
    )
    if has_auth_cred:
        from app.auth.context import Permission, has_permission, has_scope
        from app.auth.dependencies import resolve_request_auth
        from app.db.session import get_session_factory

        try:
            factory = get_session_factory()
        except RuntimeError as exc:
            raise HTTPException(
                status_code=503,
                detail="Authentication store unavailable for DLQ access.",
            ) from exc

        async with factory() as db_sess:
            resolved = await resolve_request_auth(request, db_sess)
            if resolved is None:
                raise HTTPException(status_code=401, detail="Authentication required.")
            ctx = resolved[0]
            if not has_permission(ctx, Permission.PLATFORM_ADMIN):
                raise HTTPException(
                    status_code=403,
                    detail="Platform administrator access required.",
                )
            if is_mutation and ctx.auth_type == "api_key" and not has_scope(ctx, "admin:write"):
                raise HTTPException(
                    status_code=403,
                    detail="Missing required scope: admin:write",
                )
        return

    if not require_auth and not expected_key:
        return

    if expected_key:
        raise HTTPException(
            status_code=401,
            detail="Platform administrator authentication required for administrative DLQ endpoint.",
        )

    # No ADMIN_API_KEY configured in staging/production: verify if auth store is usable, else 503.
    from app.db.session import get_session_factory

    try:
        get_session_factory()
    except RuntimeError as exc:
        raise HTTPException(
            status_code=503,
            detail="Administrative DLQ access is disabled until ADMIN_API_KEY is configured.",
        ) from exc
    raise HTTPException(
        status_code=401,
        detail="Platform administrator authentication required for administrative DLQ endpoint.",
    )


router = APIRouter(
    prefix=f"{settings.API_V1_STR}/dlq",
    tags=["dlq"],
    dependencies=[Depends(verify_dlq_access)],
)

_TASK_ID_PATTERN = re.compile(r"^[A-Za-z0-9_-]{3,80}$")

# Atomic Lua script to delete ONLY the exact raw list element matching task_id
# (supports legacy records without task_id via pre-resolved raw string equality).
_DELETE_EXACT_LUA = """
local list_key = KEYS[1]
local target_raw = ARGV[1]
local removed = redis.call('LREM', list_key, 1, target_raw)
local remaining = redis.call('LLEN', list_key)
return {removed, remaining}
"""

# Atomic Lua script to replace the exact raw list element with updated JSON.
_UPDATE_EXACT_LUA = """
local list_key = KEYS[1]
local target_raw = ARGV[1]
local updated_raw = ARGV[2]
local items = redis.call('LRANGE', list_key, 0, -1)
for i, v in ipairs(items) do
    if v == target_raw then
        redis.call('LSET', list_key, i - 1, updated_raw)
        return 1
    end
end
return 0
"""

# Runtime dependencies injected by app.main (avoids circular imports and keeps testing clean)
_deps: Dict[str, Any] = {
    "redis_client": None,
    "audit_task": None,
}


def configure_dlq_dependencies(*, redis_client: Any, audit_task: Any) -> None:
    _deps["redis_client"] = redis_client
    _deps["audit_task"] = audit_task


def classify_error_category(reasons: List[str]) -> str:
    upper = {str(r).upper() for r in reasons}
    if "LOCAL_INFERENCE_ERROR" in upper:
        return "inference_error"
    if "STRUCTURAL_FAILURE" in upper:
        return "structural_failure"
    if "RESPONSE_TRUNCATED" in upper:
        return "truncated"
    if "PROMPT_INJECTION_DETECTED" in upper or "GUARDRAIL_INTERCEPT" in upper:
        return "guardrail_block"
    if "NON_FINITE_LOGITS" in upper or "INVALID_LOGITS" in upper or "MISSING_LOGITS" in upper:
        return "invalid_confidence"
    if "LOW_LOGIT_CONFIDENCE" in upper or "HIGH_SEMANTIC_DRIFT" in upper:
        return "low_confidence"
    return "audit_failure"


def hash_prompt(text: str) -> str:
    return hashlib.sha256((text or "").encode("utf-8")).hexdigest()[:16]


def build_dlq_record(
    *,
    category: str,
    reasons: List[str],
    confidence: float,
    prompt: Optional[str] = None,
    prompt_embedding: Optional[List[float]] = None,
    response: Optional[str] = None,
    requires_action: bool = False,
    trace_id: Optional[str] = None,
    pii_detected: bool = False,
    allow_cache: bool = True,
    task_id: Optional[str] = None,
    tenant_id: Optional[str] = None,
    user_id: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Constructs a privacy-safe DLQ entry stored in Redis.
    Raw prompts, responses, and embeddings are NEVER stored for PII requests.
    """
    now_ts = time.time()
    safe_reasons = [str(r) for r in (reasons or [])]
    record: Dict[str, Any] = {
        "task_id": task_id or f"dlq_{uuid4().hex[:16]}",
        "trace_id": trace_id,
        "tenant_id": str(tenant_id) if tenant_id else None,
        "timestamp": now_ts,
        "created_at": datetime.fromtimestamp(now_ts, tz=timezone.utc).isoformat(),
        "category": category or "general_chat",
        "error_category": classify_error_category(safe_reasons),
        "reasons": safe_reasons,
        "confidence": round(float(confidence), 4),
        "retry_count": 0,
        "max_retries": settings.DLQ_MAX_RETRIES,
        "status": "pending",
        "pii_detected": bool(pii_detected or not allow_cache),
        "prompt_hash": hash_prompt(prompt or ""),
        "prompt_length": len(prompt or ""),
        "retryable": False,
        "last_retried_at": None,
        "last_error": None,
    }

    # Only keep re-audit payload for non-PII items so sensitive content never sits in DLQ
    if allow_cache and not pii_detected and prompt and prompt_embedding and response is not None:
        record["retryable"] = True
        record["retry_payload"] = {
            "prompt": prompt,
            "prompt_embedding": list(prompt_embedding),
            "response": response,
            "requires_action": bool(requires_action),
            **({"user_id": str(user_id)} if user_id else {}),
        }
    return record


def _parse_raw_record(raw: str) -> Dict[str, Any]:
    try:
        parsed = json.loads(raw)
        if not isinstance(parsed, dict):
            raise ValueError("DLQ record is not a JSON object")
    except Exception:
        legacy_id = f"legacy_{hashlib.sha256(raw.encode('utf-8')).hexdigest()[:12]}"
        return {
            "task_id": legacy_id,
            "trace_id": None,
            "timestamp": 0.0,
            "created_at": None,
            "category": "unknown",
            "error_category": "corrupt_record",
            "reasons": ["MALFORMED_DLQ_JSON"],
            "confidence": 0.0,
            "retry_count": 0,
            "max_retries": settings.DLQ_MAX_RETRIES,
            "status": "corrupt",
            "pii_detected": False,
            "prompt_hash": hash_prompt(raw),
            "prompt_length": len(raw),
            "retryable": False,
            "last_retried_at": None,
            "last_error": "Unparseable legacy DLQ payload",
        }

    # Backward-compatibility normalization for pre-Phase-2 DLQ items
    if not parsed.get("task_id"):
        parsed["task_id"] = f"legacy_{hashlib.sha256(raw.encode('utf-8')).hexdigest()[:12]}"
    ts = parsed.get("timestamp")
    if not parsed.get("created_at") and isinstance(ts, (int, float)) and ts > 0:
        parsed["created_at"] = datetime.fromtimestamp(ts, tz=timezone.utc).isoformat()
    reasons = parsed.get("reasons") if isinstance(parsed.get("reasons"), list) else []
    parsed["reasons"] = [str(r) for r in reasons]
    parsed.setdefault("error_category", classify_error_category(parsed["reasons"]))
    parsed.setdefault("category", "general_chat")
    parsed.setdefault("confidence", 0.0)
    parsed.setdefault("retry_count", 0)
    parsed.setdefault("max_retries", settings.DLQ_MAX_RETRIES)
    parsed.setdefault("status", "pending")
    parsed.setdefault("pii_detected", False)
    if "prompt_hash" not in parsed:
        parsed["prompt_hash"] = hash_prompt(str(parsed.get("prompt", "")))
    if "prompt_length" not in parsed:
        parsed["prompt_length"] = len(str(parsed.get("prompt", "")))
    parsed.setdefault("retryable", isinstance(parsed.get("retry_payload"), dict))
    parsed.setdefault("last_retried_at", None)
    parsed.setdefault("last_error", None)
    return parsed


def sanitize_dlq_record(record: Dict[str, Any]) -> Dict[str, Any]:
    """Strips prompt text and retry_payload so PII/sensitive content is NEVER returned by API."""
    return {
        "task_id": record["task_id"],
        "trace_id": record.get("trace_id"),
        "tenant_id": record.get("tenant_id"),
        "created_at": record.get("created_at"),
        "category": record.get("category", "unknown"),
        "error_category": record.get("error_category", "audit_failure"),
        "reasons": record.get("reasons", []),
        "confidence": float(record.get("confidence", 0.0)),
        "retry_count": int(record.get("retry_count", 0)),
        "max_retries": int(record.get("max_retries", settings.DLQ_MAX_RETRIES)),
        "status": record.get("status", "pending"),
        "pii_detected": bool(record.get("pii_detected", False)),
        "prompt_hash": record.get("prompt_hash", ""),
        "prompt_length": int(record.get("prompt_length", 0)),
        "retryable": bool(record.get("retryable", False)),
        "last_retried_at": record.get("last_retried_at"),
        "last_error": record.get("last_error"),
    }


def _validate_task_id(task_id: str) -> str:
    if not _TASK_ID_PATTERN.match(task_id):
        raise HTTPException(
            status_code=400,
            detail="Invalid task_id format. Must be 3-80 alphanumeric, underscore, or hyphen characters.",
        )
    return task_id


def _require_redis():
    client = _deps["redis_client"]
    if client is None:
        raise HTTPException(status_code=503, detail="Redis DLQ backend is not configured.")
    return client


async def _find_record_by_id(redis_client, task_id: str) -> Optional[Tuple[str, Dict[str, Any]]]:
    raw_items = await redis_client.lrange(settings.DLQ_REDIS_KEY, 0, -1)
    for raw in raw_items:
        parsed = _parse_raw_record(raw)
        if parsed["task_id"] == task_id:
            return raw, parsed
    return None


class DlqListResponse(BaseModel):
    timestamp: str
    total: int
    limit: int
    offset: int
    items: List[Dict[str, Any]]


@router.get("", response_model=DlqListResponse)
async def list_dlq_items(
    limit: int = Query(default=20, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
    category: Optional[str] = Query(default=None),
    status: Optional[str] = Query(default=None),
    tenant_id: Optional[str] = Query(default=None, max_length=64),
    q: Optional[str] = Query(default=None, max_length=80),
):
    """Returns paginated, PII-safe DLQ records directly from Redis (platform-admin only)."""
    redis_client = _require_redis()
    try:
        raw_items = await redis_client.lrange(settings.DLQ_REDIS_KEY, 0, -1)
    except Exception:
        raise HTTPException(status_code=503, detail="Unable to read DLQ from Redis backend.")

    DLQ_SIZE_GAUGE.set(len(raw_items))
    records = [_parse_raw_record(raw) for raw in raw_items]

    if category:
        cat_l = category.strip().lower()
        records = [r for r in records if str(r.get("category", "")).lower() == cat_l]
    if status:
        st_l = status.strip().lower()
        records = [r for r in records if str(r.get("status", "")).lower() == st_l]
    if tenant_id:
        tid_l = tenant_id.strip().lower()
        records = [r for r in records if str(r.get("tenant_id") or "").lower() == tid_l]
    if q:
        needle = q.strip().lower()
        # Search only non-PII metadata fields (never raw prompt text)
        records = [
            r
            for r in records
            if needle in str(r.get("task_id", "")).lower()
            or needle in str(r.get("trace_id") or "").lower()
            or needle in str(r.get("category", "")).lower()
            or needle in str(r.get("error_category", "")).lower()
            or needle in str(r.get("prompt_hash", "")).lower()
        ]

    total = len(records)
    page = [sanitize_dlq_record(r) for r in records[offset : offset + limit]]

    return DlqListResponse(
        timestamp=datetime.now(timezone.utc).isoformat(),
        total=total,
        limit=limit,
        offset=offset,
        items=page,
    )


@router.post("/{task_id}/retry", status_code=202)
async def retry_dlq_item(task_id: str):
    """
    Safely retries an eligible non-PII DLQ record with an idempotency lock in Redis.
    """
    _validate_task_id(task_id)
    redis_client = _require_redis()
    audit_task = _deps["audit_task"]
    if audit_task is None:
        raise HTTPException(status_code=503, detail="Celery audit task is not available.")

    lock_key = f"{settings.DLQ_REDIS_KEY}:retry_lock:{task_id}"
    try:
        lock_acquired = await redis_client.set(
            lock_key, "1", nx=True, ex=settings.DLQ_RETRY_LOCK_TTL_SECONDS
        )
    except Exception:
        raise HTTPException(status_code=503, detail="Unable to acquire DLQ retry lock.")

    if not lock_acquired:
        raise HTTPException(
            status_code=409,
            detail=f"Retry already in progress for task '{task_id}'. Please wait before retrying.",
        )

    try:
        match = await _find_record_by_id(redis_client, task_id)
        if match is None:
            await redis_client.delete(lock_key)
            raise HTTPException(status_code=404, detail=f"DLQ task '{task_id}' not found.")

        raw_item, record = match
        if record.get("pii_detected"):
            await redis_client.delete(lock_key)
            raise HTTPException(
                status_code=422,
                detail="PII-flagged DLQ records do not retain prompt payloads and cannot be auto-retried.",
            )

        retry_payload = record.get("retry_payload")
        if not isinstance(retry_payload, dict):
            await redis_client.delete(lock_key)
            raise HTTPException(
                status_code=422,
                detail="This legacy or metadata-only DLQ record lacks a retryable payload.",
            )

        retry_count = int(record.get("retry_count", 0))
        max_retries = int(record.get("max_retries", settings.DLQ_MAX_RETRIES))
        if retry_count >= max_retries:
            await redis_client.delete(lock_key)
            raise HTTPException(
                status_code=409,
                detail=f"Maximum retries ({max_retries}) reached for task '{task_id}'.",
            )

        # Update metadata BEFORE enqueuing so state accurately tracks retry attempt
        record["retry_count"] = retry_count + 1
        record["status"] = "retrying"
        record["last_retried_at"] = datetime.now(timezone.utc).isoformat()
        record["last_error"] = None

        try:
            audit_kwargs: Dict[str, Any] = {}
            if record.get("tenant_id"):
                audit_kwargs["tenant_id"] = record["tenant_id"]
            if retry_payload.get("user_id"):
                audit_kwargs["user_id"] = retry_payload["user_id"]
            audit_task.delay(
                prompt=retry_payload["prompt"],
                prompt_embedding=retry_payload["prompt_embedding"],
                response=retry_payload["response"],
                category=record["category"],
                confidence=float(record.get("confidence", 0.0)),
                reason_codes=record.get("reasons", []),
                requires_action=bool(retry_payload.get("requires_action", False)),
                allow_cache=True,
                trace_id=record.get("trace_id"),
                task_id=task_id,
                **audit_kwargs,
            )
        except Exception as exc:
            record["status"] = "retry_failed"
            record["last_error"] = f"Celery enqueue failed ({type(exc).__name__})"
            await redis_client.eval(
                _UPDATE_EXACT_LUA, 1, settings.DLQ_REDIS_KEY, raw_item, json.dumps(record)
            )
            await redis_client.delete(lock_key)
            raise HTTPException(
                status_code=503,
                detail="Failed to enqueue DLQ retry to background worker.",
            )

        updated = await redis_client.eval(
            _UPDATE_EXACT_LUA, 1, settings.DLQ_REDIS_KEY, raw_item, json.dumps(record)
        )
        if not updated:
            await redis_client.delete(lock_key)
            raise HTTPException(status_code=404, detail=f"DLQ task '{task_id}' was removed concurrently.")

        audit_store.record_dlq_event(
            task_id=task_id,
            trace_id=record.get("trace_id"),
            category=record.get("category", "unknown"),
            error_category=record.get("error_category", "audit_failure"),
            action="retried",
            retry_count=record["retry_count"],
            confidence=float(record.get("confidence", 0.0)),
            reasons=record.get("reasons", []),
        )

        return {
            "status": "retry_enqueued",
            "task_id": task_id,
            "retry_count": record["retry_count"],
            "max_retries": max_retries,
            "item": sanitize_dlq_record(record),
        }
    except HTTPException:
        raise
    except Exception:
        try:
            await redis_client.delete(lock_key)
        except Exception:
            pass
        raise HTTPException(status_code=500, detail="Unexpected DLQ retry error.")


@router.delete("/{task_id}")
async def delete_dlq_item(task_id: str):
    """Atomically deletes/acknowledges a single DLQ record matching task_id."""
    _validate_task_id(task_id)
    redis_client = _require_redis()

    try:
        match = await _find_record_by_id(redis_client, task_id)
        if match is None:
            raise HTTPException(status_code=404, detail=f"DLQ task '{task_id}' not found.")

        raw_item, record = match
        result = await redis_client.eval(
            _DELETE_EXACT_LUA, 1, settings.DLQ_REDIS_KEY, raw_item
        )
        removed, remaining = int(result[0]), int(result[1])
        if removed == 0:
            raise HTTPException(status_code=404, detail=f"DLQ task '{task_id}' no longer exists.")

        await redis_client.delete(f"{settings.DLQ_REDIS_KEY}:retry_lock:{task_id}")
        DLQ_SIZE_GAUGE.set(remaining)

        audit_store.record_dlq_event(
            task_id=task_id,
            trace_id=record.get("trace_id"),
            category=record.get("category", "unknown"),
            error_category=record.get("error_category", "audit_failure"),
            action="deleted",
            retry_count=int(record.get("retry_count", 0)),
            confidence=float(record.get("confidence", 0.0)),
            reasons=record.get("reasons", []),
        )

        return {
            "status": "deleted",
            "task_id": task_id,
            "remaining_dlq_size": remaining,
        }
    except HTTPException:
        raise
    except Exception:
        raise HTTPException(status_code=503, detail="Unable to delete DLQ item.")
