"""Reusable FastAPI authentication, CSRF, RBAC, scope, and rate-limit dependencies."""

from __future__ import annotations

import ipaddress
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

def _parse_trusted_proxy_networks(raw: str | None = None) -> list[ipaddress.IPv4Network | ipaddress.IPv6Network]:
    source = settings.TRUSTED_PROXY_IPS if raw is None else raw
    nets: list[ipaddress.IPv4Network | ipaddress.IPv6Network] = []
    for entry in (source or "").split(","):
        item = entry.strip()
        if not item:
            continue
        try:
            nets.append(ipaddress.ip_network(item, strict=False))
        except ValueError:
            continue
    return nets


def _parse_ip_safe(raw: str | None) -> ipaddress.IPv4Address | ipaddress.IPv6Address | None:
    if not raw:
        return None
    candidate = raw.strip()
    if not candidate:
        return None
    try:
        ip_obj = ipaddress.ip_address(candidate)
    except ValueError:
        return None
    if isinstance(ip_obj, ipaddress.IPv6Address) and ip_obj.ipv4_mapped is not None:
        return ip_obj.ipv4_mapped
    return ip_obj


def _is_trusted_proxy(
    ip_obj: ipaddress.IPv4Address | ipaddress.IPv6Address,
    trusted_nets: list[ipaddress.IPv4Network | ipaddress.IPv6Network],
) -> bool:
    return any(ip_obj in net for net in trusted_nets)


def get_trusted_client_ip(request: Request) -> str:
    """Returns the verified client IP honoring forwarded headers ONLY from trusted proxies.

    - When ``TRUSTED_PROXY_IPS`` is empty (default), ignores ``X-Forwarded-For`` and
      ``X-Real-IP`` completely so spoofed headers can never bypass IP rate limits.
    - When the direct peer belongs to ``TRUSTED_PROXY_IPS``, walks ``X-Forwarded-For``
      right-to-left skipping trusted proxy hops and returns the first valid untrusted IP.
    """
    peer_raw = request.client.host if request.client is not None and request.client.host else ""
    peer_ip = _parse_ip_safe(peer_raw)
    if peer_ip is None:
        return peer_raw or "unknown"

    trusted_nets = _parse_trusted_proxy_networks()
    if not trusted_nets or not _is_trusted_proxy(peer_ip, trusted_nets):
        return str(peer_ip)

    xff = request.headers.get("x-forwarded-for", "")
    if xff:
        hops = [h.strip() for h in xff.split(",") if h.strip()]
        for hop in reversed(hops):
            hop_ip = _parse_ip_safe(hop)
            if hop_ip is None:
                # Stop at malformed entry; never trust attacker-controlled entries left of it.
                break
            if not _is_trusted_proxy(hop_ip, trusted_nets):
                return str(hop_ip)

    x_real = _parse_ip_safe(request.headers.get("x-real-ip", ""))
    if x_real is not None and not _is_trusted_proxy(x_real, trusted_nets):
        return str(x_real)

    return str(peer_ip)


# Atomic Redis Lua INCR + EXPIRE (eliminates permanent key leak on crash between commands)
_ATOMIC_INCR_EXPIRE_LUA = """
local count = redis.call('INCR', KEYS[1])
if count == 1 then
    redis.call('EXPIRE', KEYS[1], ARGV[1])
end
return count
"""

# Atomic Redis Lua TPM token-budget reservation (all-or-nothing check + INCRBY + EXPIRE)
_ATOMIC_RESERVE_TPM_LUA = """
local key = KEYS[1]
local amount = tonumber(ARGV[1])
local limit = tonumber(ARGV[2])
local ttl = tonumber(ARGV[3])
local current = tonumber(redis.call('GET', key) or '0')
if current + amount > limit then
    return {0, current}
end
local updated = redis.call('INCRBY', key, amount)
local cur_ttl = redis.call('TTL', key)
if cur_ttl < 0 then
    redis.call('EXPIRE', key, ttl)
end
return {1, updated}
"""

# Atomic Redis Lua TPM reconciliation (clamps >= 0 and preserves TTL)
_ATOMIC_RECONCILE_TPM_LUA = """
local key = KEYS[1]
local delta = tonumber(ARGV[1])
local ttl = tonumber(ARGV[2])
local current = tonumber(redis.call('GET', key) or '0')
local updated = current + delta
if updated < 0 then
    updated = 0
end
redis.call('SET', key, updated, 'EX', ttl)
return updated
"""


async def check_atomic_rate_limit(redis_client: Any, key: str, limit: int, window_seconds: int = 60) -> tuple[bool, int]:
    """Returns ``(allowed, count)`` using atomic Redis Lua INCR+EXPIRE."""
    count = int(await redis_client.eval(_ATOMIC_INCR_EXPIRE_LUA, 1, key, str(window_seconds)))
    return count <= limit, count


async def reserve_atomic_token_budget(
    redis_client: Any,
    key: str,
    amount: int,
    limit: int,
    window_seconds: int = 60,
) -> tuple[bool, int]:
    """Atomically reserves ``amount`` tokens from a tenant's TPM window.

    Returns ``(allowed, total_after_or_current)``.
    """
    tokens = max(0, int(amount))
    if tokens == 0:
        return True, 0
    if tokens > int(limit):
        return False, 0
    res = await redis_client.eval(
        _ATOMIC_RESERVE_TPM_LUA, 1, key, str(tokens), str(int(limit)), str(int(window_seconds))
    )
    allowed = bool(int(res[0]))
    total = int(res[1])
    return allowed, total


async def reconcile_atomic_token_budget(
    redis_client: Any,
    key: str,
    delta: int,
    window_seconds: int = 60,
) -> int:
    """Atomically adjusts a tenant TPM reservation by ``actual - reserved`` (clamped >= 0)."""
    if delta == 0:
        return 0
    return int(
        await redis_client.eval(
            _ATOMIC_RECONCILE_TPM_LUA, 1, key, str(int(delta)), str(int(window_seconds))
        )
    )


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
    client_ip = get_trusted_client_ip(request)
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
