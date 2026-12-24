"""Reusable FastAPI authentication, CSRF, RBAC, scope, and rate-limit dependencies."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from urllib.parse import urlsplit

from fastapi import Depends, HTTPException, Request

from app.auth.context import Permission, TenantContext, has_permission, has_scope, redis_login_rate_limit_key
from app.auth.service import AuthError, resolve_api_key_context, resolve_session_context
from app.config import settings
from app.db.session import get_db_session

_SAFE_HTTP_METHODS = frozenset({"GET", "HEAD", "OPTIONS"})


def _extract_origin(value: str) -> str | None:
    """Normalizes an Origin or Referer URL to ``scheme://netloc`` lowercase."""
    raw = (value or "").strip()
    if not raw or raw.lower() == "null":
        return None
    try:
        parts = urlsplit(raw)
        if not parts.scheme or not parts.netloc:
            return None
        return f"{parts.scheme.lower()}://{parts.netloc.lower()}"
    except Exception:
        return None


def _allowed_origin_set() -> set[str]:
    """Returns strictly the explicitly configured origins from ``CORS_ALLOWED_ORIGINS``.

    Intentionally does NOT fall back to the request ``Host`` header so spoofed Host
    headers behind a misconfigured proxy can never bypass Origin validation.
    """
    return {
        norm
        for item in settings.CORS_ALLOWED_ORIGINS.split(",")
        if item.strip() and item.strip() != "*" and (norm := _extract_origin(item)) is not None
    }


def verify_request_origin(request: Request, *, required: bool = True) -> None:
    """Blocks cross-origin browser CSRF & login CSRF using strict Origin/Referer checks.

    - If ``Origin`` is present: must strictly match an explicit entry in ``CORS_ALLOWED_ORIGINS``
      (literal ``Origin: null`` is rejected).
    - Else if ``Referer`` is present: its normalized origin must strictly match ``CORS_ALLOWED_ORIGINS``.
    - If both are absent: rejected with ``403`` when ``required=True`` (always true for
      cookie-authenticated state-changing requests and staging/production login/invite).
    """
    allowed = _allowed_origin_set()

    raw_origin = request.headers.get("origin")
    if raw_origin is not None:
        norm = _extract_origin(raw_origin)
        if norm is None or norm not in allowed:
            raise HTTPException(status_code=403, detail="Cross-origin request rejected.")
        return

    raw_referer = request.headers.get("referer")
    if raw_referer is not None:
        norm = _extract_origin(raw_referer)
        if norm is None or norm not in allowed:
            raise HTTPException(status_code=403, detail="Cross-origin request rejected.")
        return

    if required:
        raise HTTPException(status_code=403, detail="Origin or Referer header required for browser session mutation.")

# Atomic Redis Lua INCR + EXPIRE (eliminates permanent key leak on crash between commands)
_ATOMIC_INCR_EXPIRE_LUA = """
local count = redis.call('INCR', KEYS[1])
if count == 1 then
    redis.call('EXPIRE', KEYS[1], ARGV[1])
end
return count
"""


async def check_atomic_rate_limit(redis_client: Any, key: str, limit: int, window_seconds: int = 60) -> tuple[bool, int]:
    """Returns ``(allowed, count)`` using atomic Redis Lua INCR+EXPIRE."""
    count = int(await redis_client.eval(_ATOMIC_INCR_EXPIRE_LUA, 1, key, str(window_seconds)))
    return count <= limit, count


async def enforce_login_rate_limit(request: Request, redis_client: Any) -> None:
    fail_closed = bool(
        settings.AUTH_RATE_LIMIT_FAIL_CLOSED
        or settings.APP_ENV in ("staging", "production")
    )
    if redis_client is None:
        if fail_closed:
            raise HTTPException(
                status_code=503,
                detail="Authentication rate limiter unavailable.",
            )
        return
    client_ip = (
        request.client.host if request.client is not None and request.client.host else "unknown"
    )
    key = redis_login_rate_limit_key(client_ip)
    try:
        allowed, _ = await check_atomic_rate_limit(
            redis_client, key, settings.LOGIN_RATE_LIMIT_PER_MINUTE, 60
        )
    except Exception:
        if fail_closed:
            raise HTTPException(
                status_code=503,
                detail="Authentication rate limiter unavailable.",
            )
        # Dev/test intentionally fail open so offline local testing remains possible.
        return
    if not allowed:
        raise HTTPException(
            status_code=429,
            detail="Too many authentication attempts. Please try again shortly.",
        )


def _extract_bearer_token(request: Request) -> str | None:
    auth_header = request.headers.get("authorization", "")
    if not auth_header:
        return None
    parts = auth_header.split(" ", 1)
    if len(parts) == 2 and parts[0].lower() == "bearer":
        return parts[1].strip()
    return None


async def resolve_request_auth(
    request: Request,
    db: Any,
) -> tuple[TenantContext, Any, Any] | None:
    """Authenticates via Bearer API key OR opaque session cookie (enforcing CSRF on mutations)."""
    trace_id = getattr(request.state, "trace_id", "")
    request_id = getattr(request.state, "request_id", trace_id)

    bearer = _extract_bearer_token(request)
    if bearer:
        resolved = await resolve_api_key_context(
            db, raw_api_key=bearer, request_id=request_id, trace_id=trace_id
        )
        if resolved is None:
            raise HTTPException(status_code=401, detail="Invalid or expired API key.")
        return resolved

    cookie_token = request.cookies.get(settings.SESSION_COOKIE_NAME)
    if not cookie_token:
        return None

    require_csrf = request.method.upper() not in _SAFE_HTTP_METHODS
    if require_csrf:
        verify_request_origin(request, required=True)
    csrf_header = request.headers.get(settings.CSRF_HEADER_NAME)
    try:
        resolved = await resolve_session_context(
            db,
            raw_session_token=cookie_token,
            csrf_header=csrf_header,
            require_csrf=require_csrf,
            request_id=request_id,
            trace_id=trace_id,
        )
    except AuthError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.detail) from exc
    if resolved is None:
        raise HTTPException(status_code=401, detail="Invalid or expired session.")
    return resolved


async def get_tenant_context(
    request: Request,
    db: Any = Depends(get_db_session),
) -> TenantContext:
    resolved = await resolve_request_auth(request, db)
    if resolved is None:
        raise HTTPException(status_code=401, detail="Authentication required.")
    return resolved[0]


async def get_auth_bundle(
    request: Request,
    db: Any = Depends(get_db_session),
) -> tuple[TenantContext, Any, Any]:
    resolved = await resolve_request_auth(request, db)
    if resolved is None:
        raise HTTPException(status_code=401, detail="Authentication required.")
    return resolved


def require_permission(perm: Permission) -> Callable[..., Any]:
    async def _dep(ctx: TenantContext = Depends(get_tenant_context)) -> TenantContext:
        if not has_permission(ctx, perm):
            raise HTTPException(status_code=403, detail="Insufficient permissions.")
        return ctx

    return _dep


def require_scope(scope: str) -> Callable[..., Any]:
    async def _dep(ctx: TenantContext = Depends(get_tenant_context)) -> TenantContext:
        if not has_scope(ctx, scope):
            raise HTTPException(status_code=403, detail=f"Missing required scope: {scope}")
        return ctx

    return _dep


async def require_platform_admin(
    ctx: TenantContext = Depends(get_tenant_context),
) -> TenantContext:
    if not has_permission(ctx, Permission.PLATFORM_ADMIN):
        raise HTTPException(status_code=403, detail="Platform administrator access required.")
    return ctx
