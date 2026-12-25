import asyncio
from datetime import datetime, timezone
import hmac
from typing import Any, Dict, Optional

import httpx
from fastapi import APIRouter, Depends, Header, HTTPException, Request

from app.config import settings
from app.database import audit_store
from app.metrics import (
    DLQ_SIZE_GAUGE,
    get_groq_runtime_status,
    get_provider_runtime_status,
    read_prometheus_metrics,
    record_circuit_breaker_metric,
    record_provider_circuit_breaker_metric,
)
from app.tracing import get_tracing_status


async def verify_observability_access(
    request: Request,
    x_api_key: Optional[str] = Header(default=None),
) -> None:
    """Protects platform telemetry endpoints in staging/production (or when opted in).

    - In ``development``/``test`` with ``OBSERVABILITY_REQUIRE_AUTH=false``, allows local access.
    - In ``staging``/``production`` (or when ``OBSERVABILITY_REQUIRE_AUTH=true``), fails closed
      and requires EITHER:
        1. Valid constant-time ``X-API-Key`` matching ``ADMIN_API_KEY``, OR
        2. Authenticated platform-admin session/API key (``Permission.PLATFORM_ADMIN``).
    """
    require_auth = bool(
        settings.OBSERVABILITY_REQUIRE_AUTH
        or settings.APP_ENV in ("staging", "production")
    )
    if not require_auth:
        return

    expected_key = settings.ADMIN_API_KEY.strip()
    if x_api_key is not None:
        if expected_key and hmac.compare_digest(x_api_key, expected_key):
            return
        raise HTTPException(
            status_code=401,
            detail="Missing or invalid X-API-Key for observability endpoint.",
        )

    has_auth_cred = bool(
        request.headers.get("authorization")
        or request.cookies.get(settings.SESSION_COOKIE_NAME)
    )
    if not has_auth_cred:
        raise HTTPException(
            status_code=401,
            detail="Platform administrator authentication required for observability endpoints.",
        )

    from app.auth.context import Permission, has_permission
    from app.auth.dependencies import resolve_request_auth
    from app.db.session import get_session_factory

    try:
        factory = get_session_factory()
    except RuntimeError as exc:
        raise HTTPException(
            status_code=503,
            detail="Authentication store unavailable for observability access.",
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


router = APIRouter(
    prefix=f"{settings.API_V1_STR}/observability",
    tags=["observability"],
    dependencies=[Depends(verify_observability_access)],
)

# Runtime dependencies injected by app.main
_deps: Dict[str, Any] = {
    "redis_client": None,
    "vector_cache": None,
    "local_llm": None,
    "model_router": None,
    "gpu_semaphore": None,
}


def configure_observability_dependencies(
    *,
    redis_client: Any,
    vector_cache: Any,
    local_llm: Any,
    model_router: Any,
    gpu_semaphore: Any,
) -> None:
    _deps.update({
        "redis_client": redis_client,
        "vector_cache": vector_cache,
        "local_llm": local_llm,
        "model_router": model_router,
        "gpu_semaphore": gpu_semaphore,
    })


async def _check_prometheus_server() -> Dict[str, Any]:
    if not settings.PROMETHEUS_URL:
        return {"status": "unconfigured", "url": None}
    # Avoid ~500ms Windows IPv6 fallback delay when probing localhost
    probe_url = settings.PROMETHEUS_URL.rstrip("/").replace("://localhost:", "://127.0.0.1:")
    try:
        async with httpx.AsyncClient(timeout=1.5) as client:
            resp = await client.get(f"{probe_url}/-/ready")
            if resp.status_code == 200:
                return {"status": "connected", "url": settings.PROMETHEUS_URL}
            return {
                "status": "degraded",
                "url": settings.PROMETHEUS_URL,
                "http_status": resp.status_code,
            }
    except Exception as exc:
        return {
            "status": "unreachable",
            "url": settings.PROMETHEUS_URL,
            "detail": str(exc)[:160],
        }


async def _read_live_redis_state() -> Dict[str, Any]:
    redis_client = _deps["redis_client"]
    if redis_client is None:
        return {"redis_status": "unconfigured", "dlq_size": None, "breaker_state": None}
    try:
        ping_ok = bool(await redis_client.ping())
        if not ping_ok:
            return {"redis_status": "disconnected", "dlq_size": None, "breaker_state": None}
        dlq_len = int(await redis_client.llen(settings.DLQ_REDIS_KEY))
        DLQ_SIZE_GAUGE.set(dlq_len)
        raw_state = await redis_client.get("circuit_breaker:groq:state")
        breaker_state = raw_state if raw_state else "CLOSED"
        record_circuit_breaker_metric(breaker_state)
        return {
            "redis_status": "connected",
            "dlq_size": dlq_len,
            "breaker_state": breaker_state,
        }
    except Exception as exc:
        return {
            "redis_status": "disconnected",
            "dlq_size": None,
            "breaker_state": None,
            "detail": str(exc)[:160],
        }


def _check_qdrant() -> Dict[str, Any]:
    vc = _deps["vector_cache"]
    if vc is None:
        return {"status": "unconfigured", "url": settings.QDRANT_URL}
    if settings.EMBEDDING_MODE == "disabled" and not getattr(vc, "is_initialized", True):
        return {
            "status": "disabled",
            "url": settings.QDRANT_URL,
            "detail": "EMBEDDING_MODE=disabled; semantic cache inactive.",
        }
    try:
        vc.client.get_collections()
        return {"status": "connected", "url": settings.QDRANT_URL}
    except Exception as exc:
        return {"status": "disconnected", "url": settings.QDRANT_URL, "detail": str(exc)[:160]}


async def _read_provider_breaker_states(model_router: Any) -> Dict[str, str]:
    redis_client = _deps["redis_client"]
    registry = getattr(model_router, "provider_registry", None)
    if registry is None or redis_client is None:
        return {}
    states: Dict[str, str] = {}
    for pid in registry.list_provider_ids():
        if pid == "local_qwen":
            continue
        key = "circuit_breaker:groq:state" if pid == "groq" else f"cb:{pid}:state"
        try:
            raw = await redis_client.get(key)
            state = raw.decode("utf-8") if isinstance(raw, bytes) else (raw or "CLOSED")
            states[pid] = state
            record_provider_circuit_breaker_metric(pid, state)
        except Exception:
            states[pid] = "UNKNOWN"
    return states


async def _build_health_report() -> Dict[str, Any]:
    redis_info = await _read_live_redis_state()
    qdrant_info = await asyncio.to_thread(_check_qdrant)
    prom_info = await _check_prometheus_server()
    pg_info = audit_store.get_status()
    otel_info = get_tracing_status()

    local_llm = _deps["local_llm"]
    gpu_sem = _deps["gpu_semaphore"]
    model_router = _deps["model_router"]

    registry = getattr(model_router, "provider_registry", None)
    breaker_states = await _read_provider_breaker_states(model_router)
    registered_providers: list[Dict[str, Any]] = []
    if registry is not None:
        for entry in registry.describe_providers():
            pid = entry["provider_id"]
            runtime = get_provider_runtime_status(pid)
            registered_providers.append({
                "provider_id": pid,
                "provider_type": entry["provider_type"],
                "runtime_status": runtime["status"],
                "circuit_breaker_state": breaker_states.get(pid, "N/A" if pid == "local_qwen" else "CLOSED"),
            })

    groq_configured = bool(getattr(model_router, "groq_client", None))
    breaker_state = redis_info.get("breaker_state") or "UNKNOWN"
    groq_runtime = get_groq_runtime_status()
    groq_model_status = groq_runtime["status"] if groq_configured else "unconfigured"

    if not groq_configured:
        groq_status = "unconfigured"
        groq_detail = "No GROQ_API_KEY configured; local GPU fallback only."
    elif groq_model_status == "available":
        groq_status = "operational"
        groq_detail = groq_runtime["detail"]
    elif groq_model_status == "unavailable":
        groq_status = "model_unavailable"
        groq_detail = groq_runtime["detail"]
    elif groq_model_status == "error":
        groq_status = "error"
        groq_detail = groq_runtime["detail"]
    else:
        groq_status = "configured_unverified"
        groq_detail = (
            "API key present; model completion not yet verified in this process "
            "(circuit breaker tracks failures only, not model availability)."
        )

    core_healthy = (
        redis_info["redis_status"] == "connected"
        and qdrant_info["status"] in ("connected", "disabled")
    )
    overall_status = (
        "degraded"
        if (not core_healthy or groq_status in ("model_unavailable", "error"))
        else "healthy"
    )

    return {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "status": overall_status,
        "dependencies": {
            "fastapi_gateway": {"status": "online", "version": settings.VERSION},
            "redis": {
                "status": redis_info["redis_status"],
                **({"detail": redis_info["detail"]} if "detail" in redis_info else {}),
            },
            "qdrant": qdrant_info,
            "local_inference": {
                "status": "ready" if local_llm is not None else "disabled",
                "device": getattr(local_llm, "device", "none") if local_llm is not None else "none",
                "model_id": getattr(local_llm, "model_id", "none") if local_llm is not None else "none",
                "busy": bool(gpu_sem.locked()) if gpu_sem is not None else False,
            },
            "groq_cloud": {
                "status": groq_status,
                "configured": groq_configured,
                "model": settings.GROQ_MODEL,
                "model_status": groq_model_status,
                "circuit_breaker_state": breaker_state,
                "detail": groq_detail,
            },
            "providers": {
                "registered_count": len(registered_providers),
                "registered": registered_providers,
            },
            "prometheus": prom_info,
            "postgres": pg_info,
            "opentelemetry": otel_info,
        },
    }


@router.get("/health")
async def observability_health():
    """Returns live dependency health without exposing secrets or PII."""
    return await _build_health_report()


@router.get("/metrics")
async def observability_metrics():
    """Returns structured snapshot directly from the Prometheus client registry."""
    redis_info = await _read_live_redis_state()
    prom_info = await _check_prometheus_server()
    snapshot = read_prometheus_metrics()
    return {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "source": "in_process_prometheus_registry",
        "prometheus_server": prom_info,
        "redis_live_state": redis_info["redis_status"],
        "metrics": snapshot,
    }


@router.get("/summary")
async def observability_summary():
    """
    Combined real-time observability snapshot powering the frontend dashboard.
    All values come directly from Prometheus registry, Redis, Qdrant, and configured subsystems.
    """
    health = await _build_health_report()
    snapshot = read_prometheus_metrics()

    # Enrich GPU section with device identity and live cache threshold
    local_llm = _deps["local_llm"]
    gpu_sem = _deps["gpu_semaphore"]
    snapshot["gpu"]["device"] = getattr(local_llm, "device", "unknown")
    snapshot["gpu"]["model_id"] = getattr(local_llm, "model_id", "unknown")
    snapshot["gpu"]["semaphore_locked"] = bool(gpu_sem.locked()) if gpu_sem is not None else False
    snapshot["cache"]["exact_threshold"] = settings.CACHE_SIMILARITY_THRESHOLD
    snapshot["cache"]["near_miss_threshold"] = settings.NEAR_MISS_THRESHOLD

    # Reflect live Redis circuit-breaker state when Redis is reachable
    groq_dep = health["dependencies"]["groq_cloud"]
    if groq_dep["circuit_breaker_state"] != "UNKNOWN":
        snapshot["circuit_breaker"]["state"] = groq_dep["circuit_breaker_state"]

    return {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "overall_status": health["status"],
        "metrics_source": "in_process_prometheus_registry",
        "durable_history_enabled": health["dependencies"]["postgres"]["status"] == "connected",
        **snapshot,
        "dependencies": health["dependencies"],
    }
