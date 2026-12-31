import os
from contextlib import asynccontextmanager
from dotenv import load_dotenv


# --- 0. FORCE SYSTEM ENVIRONMENT LOCK ---
# Must happen before any other imports so Hugging Face / PyTorch respect the D: drive rule
load_dotenv()
if os.name == "nt":
    os.environ.setdefault("HF_HOME", r"D:\projects\ai-orchestrator\hf_cache")
    os.environ.setdefault("TORCH_HOME", r"D:\projects\ai-orchestrator\hf_cache\torch")
    print(f"🔒 Gateway Storage Lock: Routing all AI models to: {os.environ.get('HF_HOME')}")

import asyncio
import hmac
import time
from typing import List, Optional
from uuid import uuid4
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from prometheus_fastapi_instrumentator import Instrumentator
import redis.asyncio as redis

from app.auth.dependencies import check_atomic_rate_limit, get_trusted_client_ip
from app.auth.router import configure_auth_dependencies, router as auth_router
from app.cache import vector_cache
from app.config import settings
from app.database import audit_store
from app.db.session import check_postgres_health, dispose_db_engine
from app.dlq import configure_dlq_dependencies, router as dlq_router
from app.guardrail import guardrail, input_guardrail
from app.metrics import (
    CACHE_EVENTS_COUNTER,
    DLQ_SIZE_GAUGE,
    record_chat_metrics,
    record_circuit_breaker_metric,
)
from app.nlp import classifier, detect_and_mask_pii, normalize_intent_category
from app.observability import (
    configure_observability_dependencies,
    router as observability_router,
)
from app.openai_api import (
    configure_openai_dependencies,
    router as openai_router,
)
from app.providers.factory import populate_default_registry
from app.providers.registry import ProviderRegistry
from app.router import HybridRouter
from app.schemas import ChatRequest, ChatResponse
from app.tasks import audit_and_cache_response
from app.tracing import (
    configure_tracing,
    get_current_trace_id_hex,
    inject_trace_context,
    start_span,
)

# Initialize OpenTelemetry SDK safely (no network calls unless OTEL_EXPORTER=otlp)
configure_tracing()

RATE_LIMIT_EXEMPT_PATHS = frozenset({
    "/health",
    "/health/live",
    "/health/ready",
    "/ready",
    "/metrics",
    "/docs",
    "/openapi.json",
    "/redoc",
})

redis_client = redis.from_url(settings.REDIS_URL, decode_responses=True)

# --- 1. BOOT OPTIONAL LOCAL INFERENCE (disabled by default for CPU-only/cloud gateway) ---
# Providers are registered LAZILY in lifespan startup (zero network/adapter creation on import).
local_llm = None
if settings.LOCAL_INFERENCE_ENABLED:
    from app.local_ml import LocalInferenceEngine

    print("\n⏳ Gateway Starting: Loading AI Model into local inference device...")
    local_llm = LocalInferenceEngine()
provider_registry = ProviderRegistry()
model_router = HybridRouter(local_llm, redis_client, provider_registry=provider_registry)

# --- 2. VRAM CONCURRENCY LOCK (single-flight default = 1 for RTX 4050) ---
gpu_semaphore = asyncio.Semaphore(settings.SEMAPHORE_LIMIT)

# Wire shared runtime dependencies into Observability & DLQ API routers
configure_observability_dependencies(
    redis_client=redis_client,
    vector_cache=vector_cache,
    local_llm=local_llm,
    model_router=model_router,
    gpu_semaphore=gpu_semaphore,
)
configure_dlq_dependencies(
    redis_client=redis_client,
    audit_task=audit_and_cache_response,
)
configure_auth_dependencies(redis_client=redis_client)

background_tasks: set[asyncio.Task] = set()


def _classify_prompt_sync(safe_prompt: str) -> tuple[dict, list[float] | None]:
    """Runs intent classification (and lazy local embedding) off the asyncio event loop."""
    if hasattr(classifier, "classify_with_embedding"):
        return classifier.classify_with_embedding(safe_prompt)
    intent_data = classifier.classify(safe_prompt)
    embedding = classifier.model.encode([safe_prompt])[0].tolist()
    return intent_data, embedding


configure_openai_dependencies(
    redis_client=redis_client,
    vector_cache=vector_cache,
    model_router=model_router,
    audit_task=audit_and_cache_response,
    classify_fn=_classify_prompt_sync,
)


def _search_cache_sync(
    *,
    prompt_embedding: list[float],
    threshold: float,
    tenant_id: str | None = None,
    user_id: str | None = None,
):
    """Runs Qdrant collection init/verification + search off the asyncio event loop."""
    if tenant_id is not None:
        return vector_cache.search_cache(
            query_embedding=prompt_embedding,
            threshold=threshold,
            tenant_id=tenant_id,
            user_id=user_id,
        )
    return vector_cache.search_cache(
        query_embedding=prompt_embedding,
        threshold=threshold,
    )


async def _dlq_metrics_heartbeat() -> None:
    """Updates DLQ size and circuit-breaker gauges every second. GPU gauges are owned by HybridRouter."""
    print("💓 Metrics Heartbeat Started!")
    try:
        while True:
            try:
                dlq_len = await redis_client.llen(settings.DLQ_REDIS_KEY)
                DLQ_SIZE_GAUGE.set(dlq_len)
                raw_state = await redis_client.get("circuit_breaker:groq:state")
                record_circuit_breaker_metric(raw_state if raw_state else "CLOSED")
            except Exception:
                pass
            await asyncio.sleep(1)
    except asyncio.CancelledError:
        return


@asynccontextmanager
async def lifespan(_app: FastAPI):
    # Optional PostgreSQL schema initialization (silently skipped when disabled)
    audit_store.init_schema()
    # Lazily populate configured LLM providers (zero network calls, validated URLs/env refs)
    populate_default_registry(provider_registry, local_llm=local_llm)
    task = asyncio.create_task(_dlq_metrics_heartbeat())
    background_tasks.add(task)
    task.add_done_callback(background_tasks.discard)
    try:
        yield
    finally:
        task.cancel()
        try:
            await task
        except asyncio.CancelledError:
            pass
        try:
            await provider_registry.close_all()
        except Exception:
            pass
        try:
            await redis_client.aclose()
        except Exception:
            pass
        try:
            await dispose_db_engine()
        except Exception:
            pass


_docs_enabled = settings.api_docs_enabled()
app = FastAPI(
    title=settings.PROJECT_NAME,
    version=settings.VERSION,
    description="Universal AI Response Orchestrator Gateway (Hybrid Edition)",
    lifespan=lifespan,
    docs_url="/docs" if _docs_enabled else None,
    redoc_url="/redoc" if _docs_enabled else None,
    openapi_url="/openapi.json" if _docs_enabled else None,
)


@app.exception_handler(Exception)
async def _safe_unhandled_exception_handler(request: Request, _exc: Exception):
    """Prevents stack traces, secrets, or sensitive prompt text from leaking in 500 responses."""
    trace_id = getattr(request.state, "trace_id", "unknown")
    return JSONResponse(
        status_code=500,
        content={
            "detail": "Internal gateway error.",
            "trace_id": trace_id,
        },
        headers={"X-Trace-Id": trace_id},
    )

app.include_router(auth_router)
app.include_router(observability_router)
app.include_router(dlq_router)
app.include_router(openai_router)

Instrumentator().instrument(app).expose(app)


def build_chat_metadata(
    *,
    source: str,
    intent_category: str,
    confidence: float,
    reason_codes: List[str],
    requires_action: bool,
    cache_hit: bool,
    pii_detected: bool,
    trace_id: str,
    audit_enqueued: bool = False,
    cache_score: Optional[float] = None,
    pii_types: Optional[List[str]] = None,
    status: Optional[str] = None,
) -> dict:
    """Produces a consistent metadata schema across cache hits, misses, blocks, and fallbacks."""
    metadata = {
        "source": source,
        "intent_category": intent_category,
        "confidence": round(max(0.0, min(1.0, float(confidence))), 4),
        "reason_codes": list(reason_codes),
        "requires_action": bool(requires_action),
        "cache_hit": bool(cache_hit),
        "pii_detected": bool(pii_detected),
        "pii_types": list(pii_types or []),
        "audit_enqueued": bool(audit_enqueued),
        "trace_id": trace_id,
    }
    if cache_score is not None:
        metadata["cache_score"] = round(float(cache_score), 4)
    if status is not None:
        metadata["status"] = status
    return metadata


def _finalize_chat_observation(
    *,
    start_perf: float,
    trace_id: str,
    session_id: str,
    outcome: str,
    metadata: dict,
) -> None:
    latency_s = max(0.0, time.perf_counter() - start_perf)
    record_chat_metrics(
        trace_id=trace_id,
        outcome=outcome,
        source=metadata["source"],
        intent_category=metadata["intent_category"],
        cache_hit=metadata["cache_hit"],
        pii_detected=metadata["pii_detected"],
        pii_types=metadata.get("pii_types", []),
        latency_seconds=latency_s,
        confidence=metadata["confidence"],
        reason_codes=metadata["reason_codes"],
    )
    # Optional durable PII-free audit record in PostgreSQL (no-op when disabled)
    audit_store.record_request_audit(
        trace_id=trace_id,
        session_id=session_id,
        intent_category=metadata["intent_category"],
        execution_source=metadata["source"],
        outcome=outcome,
        cache_hit=metadata["cache_hit"],
        pii_detected=metadata["pii_detected"],
        pii_types=metadata.get("pii_types", []),
        confidence=metadata["confidence"],
        requires_action=metadata["requires_action"],
        latency_ms=latency_s * 1000.0,
        reason_codes=metadata["reason_codes"],
    )


def parse_session_messages(
    raw_history: List[str],
    max_chars: Optional[int] = None,
) -> List[dict[str, str]]:
    """
    Converts Redis 'User: ...' / 'AI: ...' strings into chronological structured
    {'role': 'user'|'assistant', 'content': ...} messages for native chat templates.
    - Deduplicates consecutive identical turns.
    - Enforces complete user->assistant pairs (no orphans).
    - Trims oldest turns first when exceeding max_chars context budget.
    """
    budget = settings.SESSION_HISTORY_MAX_CHARS if max_chars is None else int(max_chars)
    parsed: List[dict[str, str]] = []
    for entry in raw_history or []:
        if not isinstance(entry, str):
            continue
        if entry.startswith("User: "):
            role, content = "user", entry[6:].strip()
        elif entry.startswith("AI: "):
            role, content = "assistant", entry[4:].strip()
        else:
            continue
        if not content:
            continue
        parsed.append({"role": role, "content": content})

    # Keep only valid chronological user -> assistant pairs
    pairs: List[tuple[dict[str, str], dict[str, str]]] = []
    i = 0
    while i < len(parsed) - 1:
        if parsed[i]["role"] == "user" and parsed[i + 1]["role"] == "assistant":
            pair = (parsed[i], parsed[i + 1])
            # Drop consecutive duplicate turns
            if not pairs or (
                pairs[-1][0]["content"] != pair[0]["content"]
                or pairs[-1][1]["content"] != pair[1]["content"]
            ):
                pairs.append(pair)
            i += 2
        else:
            i += 1

    # Retain newest complete pairs within character budget
    selected: List[tuple[dict[str, str], dict[str, str]]] = []
    total_chars = 0
    for pair in reversed(pairs):
        pair_chars = len(pair[0]["content"]) + len(pair[1]["content"])
        if selected and total_chars + pair_chars > budget:
            break
        selected.append(pair)
        total_chars += pair_chars
    selected.reverse()

    messages: List[dict[str, str]] = []
    for user_msg, ai_msg in selected:
        messages.append(user_msg)
        messages.append(ai_msg)
    return messages


async def get_recent_session_history(session_key: str) -> List[str]:
    """
    Reads the newest N retained messages from Redis (tail of the RPUSH list)
    and guarantees complete User/AI turn pairs.
    """
    read_count = max(2, settings.SESSION_HISTORY_READ_MESSAGES)
    if read_count % 2 != 0:
        read_count -= 1
    history = list(await redis_client.lrange(session_key, -read_count, -1))
    if len(history) % 2 != 0:
        history = history[1:]
    return history


async def append_session_turn(session_key: str, user_text: str, ai_text: str) -> None:
    """Appends one complete User/AI turn to Redis and trims to the latest window."""
    max_messages = max(2, settings.SESSION_HISTORY_MAX_MESSAGES)
    if max_messages % 2 != 0:
        max_messages += 1
    await redis_client.rpush(session_key, f"User: {user_text}", f"AI: {ai_text}")
    await redis_client.ltrim(session_key, -max_messages, -1)
    await redis_client.expire(session_key, settings.SESSION_TTL_SECONDS)


# --- STAGE 1: Defense Middleware ---
# Registered BEFORE CORSMiddleware so CORSMiddleware wraps this middleware (outermost),
# guaranteeing that even HTTP 429 responses include CORS headers.
@app.middleware("http")
async def gateway_defense_middleware(request: Request, call_next):
    path = request.url.path
    start_time = time.perf_counter()

    with start_span(
        f"http.{request.method} {path}",
        {"http.method": request.method, "http.route": path},
    ) as span:
        otel_trace_id = get_current_trace_id_hex()
        trace_id = otel_trace_id or str(uuid4())
        request.state.trace_id = trace_id
        span.set_attribute("orchestrator.trace_id", trace_id)

        # Fail-closed authentication guard for /metrics in staging/production or when opted in
        require_metrics_auth = bool(
            settings.METRICS_REQUIRE_AUTH
            or (
                settings.APP_ENV in ("staging", "production")
                and not settings.METRICS_ALLOW_UNAUTH_INTERNAL
            )
        )
        if path == "/metrics" and require_metrics_auth:
            token = settings.METRICS_AUTH_TOKEN.strip()
            process_time = time.perf_counter() - start_time
            if not token:
                span.set_attribute("http.status_code", 503)
                return JSONResponse(
                    status_code=503,
                    content={"detail": "Metrics endpoint disabled until METRICS_AUTH_TOKEN is configured."},
                    headers={
                        "X-Trace-Id": trace_id,
                        "X-Process-Time-Sec": str(round(process_time, 4)),
                        "Cache-Control": "no-store",
                    },
                )
            auth_header = request.headers.get("authorization", "")
            expected = f"Bearer {token}"
            if not hmac.compare_digest(auth_header, expected):
                span.set_attribute("http.status_code", 401)
                return JSONResponse(
                    status_code=401,
                    content={"detail": "Unauthorized metrics access."},
                    headers={
                        "X-Trace-Id": trace_id,
                        "X-Process-Time-Sec": str(round(process_time, 4)),
                        "WWW-Authenticate": "Bearer",
                        "Cache-Control": "no-store",
                    },
                )

        should_rate_limit = (
            request.method != "OPTIONS"
            and path not in RATE_LIMIT_EXEMPT_PATHS
            and not path.startswith("/v1/")
            and not path.startswith(f"{settings.API_V1_STR}/auth")
            and not path.startswith(f"{settings.API_V1_STR}/observability")
            and not path.startswith(f"{settings.API_V1_STR}/dlq")
        )

        if should_rate_limit:
            fail_closed = bool(
                settings.RATE_LIMIT_FAIL_CLOSED
                or settings.APP_ENV in ("staging", "production")
            )
            client_ip = get_trusted_client_ip(request)
            redis_key = f"rate_limit:{client_ip}"
            try:
                allowed, _count = await check_atomic_rate_limit(
                    redis_client, redis_key, settings.RATE_LIMIT_PER_MINUTE, 60
                )
            except Exception as exc:
                print(f"Redis rate-limit warning ({type(exc).__name__})")
                if fail_closed:
                    process_time = time.perf_counter() - start_time
                    span.set_attribute("http.status_code", 503)
                    return JSONResponse(
                        status_code=503,
                        content={"detail": "Rate limiter unavailable."},
                        headers={
                            "X-Trace-Id": trace_id,
                            "X-Process-Time-Sec": str(round(process_time, 4)),
                        },
                    )
                allowed = True

            if not allowed:
                process_time = time.perf_counter() - start_time
                span.set_attribute("http.status_code", 429)
                return JSONResponse(
                    status_code=429,
                    content={"detail": "Rate limit exceeded."},
                    headers={
                        "X-Trace-Id": trace_id,
                        "X-Process-Time-Sec": str(round(process_time, 4)),
                        "Retry-After": "60",
                    },
                )

        response = await call_next(request)
        process_time = time.perf_counter() - start_time
        span.set_attribute("http.status_code", response.status_code)
        response.headers["X-Trace-Id"] = trace_id
        response.headers["X-Process-Time-Sec"] = str(round(process_time, 4))
        response.headers.setdefault("X-Content-Type-Options", "nosniff")
        response.headers.setdefault("X-Frame-Options", "DENY")
        response.headers.setdefault("Referrer-Policy", "no-referrer")
        if path == "/metrics" or path.startswith("/v1/") or path.startswith(f"{settings.API_V1_STR}/"):
            response.headers.setdefault("Cache-Control", "no-store")
        return response


# --- CORS MIDDLEWARE (added AFTER http middleware so it executes outermost) ---
_allowed_origins = [
    origin.strip()
    for origin in settings.CORS_ALLOWED_ORIGINS.split(",")
    if origin.strip()
] or ["http://localhost:5173"]

app.add_middleware(
    CORSMiddleware,
    allow_origins=_allowed_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
async def health_check():
    return {"status": "alive", "version": settings.VERSION}


@app.get("/health/live")
async def liveness_probe():
    """Process liveness probe — zero external dependency checks."""
    return {"status": "alive", "version": settings.VERSION}


async def _probe_qdrant_nonblocking() -> str:
    if settings.EMBEDDING_MODE == "disabled" and not getattr(vector_cache, "is_initialized", True):
        return "disabled"
    try:
        # Offload synchronous qdrant-client call so the async event loop never blocks.
        await asyncio.to_thread(vector_cache.client.get_collections)
        return "connected"
    except Exception:
        return "disconnected"


async def _probe_redis() -> str:
    try:
        return "connected" if bool(await redis_client.ping()) else "disconnected"
    except Exception:
        return "disconnected"


@app.get("/health/ready")
async def health_readiness_probe():
    """Non-blocking V2 readiness probe distinguishing required vs optional dependencies."""
    redis_status, qdrant_status, postgres_info = await asyncio.gather(
        _probe_redis(),
        _probe_qdrant_nonblocking(),
        check_postgres_health(),
    )

    postgres_status = postgres_info["status"]
    postgres_ok = (not postgres_info["required"]) or postgres_status == "connected"
    qdrant_ok = qdrant_status in ("connected", "disabled")
    redis_ok = redis_status == "connected"
    is_ready = postgres_ok and qdrant_ok and redis_ok

    payload = {
        "status": "ready" if is_ready else "degraded",
        "version": settings.VERSION,
        "dependencies": {
            "postgres": postgres_info,
            "redis": {"status": redis_status, "required": True},
            "qdrant": {"status": qdrant_status, "required": settings.EMBEDDING_MODE != "disabled"},
            "local_inference": {
                "status": "ready" if local_llm is not None else "disabled",
                "required": False,
                "device": getattr(local_llm, "device", "disabled") if local_llm is not None else "disabled",
            },
            "providers": {
                "registered_count": len(provider_registry),
                "registered_ids": provider_registry.list_provider_ids(),
                "required": False,
            },
        },
    }
    return JSONResponse(status_code=200 if is_ready else 503, content=payload)


@app.get("/ready")
async def readiness_check():
    redis_status, qdrant_status = await asyncio.gather(
        _probe_redis(),
        _probe_qdrant_nonblocking(),
    )

    is_ready = redis_status == "connected" and qdrant_status in ("connected", "disabled")
    payload = {
        "status": "ready" if is_ready else "degraded",
        "redis": redis_status,
        "qdrant": qdrant_status,
        "gpu_device": getattr(local_llm, "device", "disabled") if local_llm is not None else "disabled",
        "gpu_is_busy": gpu_semaphore.locked(),
    }
    return JSONResponse(status_code=200 if is_ready else 503, content=payload)


# --- STAGE 2, 3, 4, 8 & 11: The Enterprise Pipeline ---
@app.post(f"{settings.API_V1_STR}/chat", response_model=ChatResponse)
async def chat_endpoint(request: ChatRequest, fast_req: Request):
    tenant_ctx = None
    has_auth_cred = bool(
        fast_req.headers.get("authorization")
        or fast_req.cookies.get(settings.SESSION_COOKIE_NAME)
    )
    if has_auth_cred:
        from app.auth.context import Permission, has_permission
        from app.auth.dependencies import resolve_request_auth
        from app.db.session import get_session_factory

        try:
            factory = get_session_factory()
        except RuntimeError:
            return JSONResponse(
                status_code=503,
                content={"detail": "Authentication store is currently unavailable."},
            )
        async with factory() as db_sess:
            resolved = await resolve_request_auth(fast_req, db_sess)
            if resolved is None:
                return JSONResponse(status_code=401, content={"detail": "Authentication required."})
            tenant_ctx = resolved[0]
            if not has_permission(tenant_ctx, Permission.CHAT_INVOKE):
                return JSONResponse(status_code=403, content={"detail": "Missing required scope: chat:invoke"})
    elif not settings.ALLOW_LEGACY_UNAUTH_CHAT:
        return JSONResponse(
            status_code=403,
            content={"detail": "Legacy unauthenticated /api/v1/chat is disabled."},
        )
    start_perf = time.perf_counter()
    current_trace_id = getattr(fast_req.state, "trace_id", "unknown")

    # --- PASS 1: INBOUND SECURITY GUARDRAIL ---
    with start_span("guardrail.input_check") as gr_span:
        is_safe_input, input_violations = input_guardrail.verify_input(request.prompt)
        gr_span.set_attribute("guardrail.safe", bool(is_safe_input))
        gr_span.set_attribute("guardrail.violations", input_violations)

    if not is_safe_input:
        print(f"🛑 [GUARDRAIL] Blocked inbound request: {input_violations}")
        CACHE_EVENTS_COUNTER.labels(result="bypassed_blocked").inc()
        meta = build_chat_metadata(
            source="input_guardrail",
            intent_category="security_violation",
            confidence=0.0,
            reason_codes=input_violations,
            requires_action=False,
            cache_hit=False,
            pii_detected=False,
            audit_enqueued=False,
            trace_id=current_trace_id,
        )
        _finalize_chat_observation(
            start_perf=start_perf,
            trace_id=current_trace_id,
            session_id=request.session_id,
            outcome="blocked",
            metadata=meta,
        )
        return ChatResponse(
            response="Request blocked due to security policy violation.",
            metadata=meta,
        )

    # 1. Detect & scrub PII, then classify intent using canonical taxonomy
    with start_span("privacy.pii_masking") as pii_span:
        safe_prompt, pii_types = detect_and_mask_pii(request.prompt)
        has_pii = bool(pii_types)
        pii_span.set_attribute("privacy.pii_detected", has_pii)
        pii_span.set_attribute("privacy.pii_types", pii_types)

    with start_span("nlp.intent_classification") as intent_span:
        # Offload CPU-bound embedding inference & lazy model load off the FastAPI event loop.
        intent_data, prompt_embedding = await asyncio.to_thread(
            _classify_prompt_sync, safe_prompt
        )
        canonical_intent = normalize_intent_category(intent_data.get("category"))
        is_followup = bool(intent_data.get("is_followup", False))
        is_ambiguous = bool(intent_data.get("is_ambiguous", False))
        intent_span.set_attribute("intent.category", canonical_intent)
        intent_span.set_attribute("intent.confidence", float(intent_data.get("confidence", 0.0)))
        intent_span.set_attribute("intent.is_followup", is_followup)
        intent_span.set_attribute("intent.is_ambiguous", is_ambiguous)

    session_key = (
        f"sess_hot:{tenant_ctx.tenant_id}:{request.session_id}"
        if tenant_ctx is not None
        else f"session:{request.session_id}"
    )

    # --- STAGE 11: LOAD STRUCTURED CONVERSATION HISTORY (before cache check so follow-ups stay contextual) ---
    try:
        previous_history_raw = await get_recent_session_history(session_key)
    except Exception as mem_err:
        print(f"Redis session memory warning: {mem_err}")
        previous_history_raw = []
    structured_history = parse_session_messages(previous_history_raw)
    bypass_cache_for_followup = is_followup and len(structured_history) > 0

    # --- THREE-TIER SEMANTIC ROUTER ---
    # Bypassed for PII (prevents cross-user leakage), active follow-ups, or when embeddings are disabled.
    rag_context = ""
    if not has_pii and not bypass_cache_for_followup and prompt_embedding is not None:
        cached_result = None
        cache_lookup_failed = False
        try:
            with start_span("cache.qdrant_lookup") as cache_span:
                cached_result = await asyncio.to_thread(
                    _search_cache_sync,
                    prompt_embedding=prompt_embedding,
                    threshold=settings.NEAR_MISS_THRESHOLD,
                    tenant_id=str(tenant_ctx.tenant_id) if tenant_ctx is not None else None,
                    user_id=str(tenant_ctx.user_id) if tenant_ctx is not None else None,
                )
                cache_span.set_attribute("cache.found", bool(cached_result))
                if cached_result:
                    cache_span.set_attribute("cache.score", float(cached_result["score"]))
        except Exception as cache_err:
            cache_lookup_failed = True
            print(f"⚠️ [CACHE] Qdrant lookup unavailable (degrading to live inference): {cache_err}")
            CACHE_EVENTS_COUNTER.labels(result="error").inc()

        if cached_result:
            hit_score = float(cached_result["score"])
            hit_payload = cached_result.get("payload") or {}

            # TIER 1: Exact Match (Bypass Inference)
            if hit_score >= settings.CACHE_SIMILARITY_THRESHOLD and "response" in hit_payload:
                print(f"🎯 [CACHE] Exact match found (Score: {hit_score:.4f}). Bypassing GPU.")
                CACHE_EVENTS_COUNTER.labels(result="hit").inc()
                cached_answer = hit_payload["response"]
                cached_category = normalize_intent_category(
                    hit_payload.get("category"), fallback=canonical_intent
                )
                cached_confidence = hit_payload.get("confidence_score", 0.90)
                cached_requires_action = bool(hit_payload.get("requires_action", False))

                try:
                    await append_session_turn(session_key, safe_prompt, cached_answer)
                except Exception as mem_err:
                    print(f"Redis session memory warning: {mem_err}")

                meta = build_chat_metadata(
                    source="qdrant_semantic_cache",
                    intent_category=cached_category,
                    confidence=cached_confidence,
                    reason_codes=["CACHE_HIT"],
                    requires_action=cached_requires_action,
                    cache_hit=True,
                    pii_detected=False,
                    audit_enqueued=False,
                    cache_score=hit_score,
                    trace_id=current_trace_id,
                )
                _finalize_chat_observation(
                    start_perf=start_perf,
                    trace_id=current_trace_id,
                    session_id=request.session_id,
                    outcome="success",
                    metadata=meta,
                )
                return ChatResponse(response=cached_answer, metadata=meta)

            # TIER 2: Near-Miss RAG Injection
            elif "response" in hit_payload:
                CACHE_EVENTS_COUNTER.labels(result="rag_near_miss").inc()
                print(
                    f"🧠 [RAG] Near-miss found (Score: {hit_score:.4f}). Injecting historical context to ground the AI."
                )
                rag_context = (
                    "\n\n[RETRIEVED KNOWLEDGE BASE]:\n"
                    "Use the following verified historical data only if directly relevant to the user's question:\n"
                    f"{hit_payload['response']}\n\n"
                )
            else:
                CACHE_EVENTS_COUNTER.labels(result="miss").inc()
        elif not cache_lookup_failed:
            CACHE_EVENTS_COUNTER.labels(result="miss").inc()
    elif has_pii:
        CACHE_EVENTS_COUNTER.labels(result="bypassed_pii").inc()
        print(f"🔒 [PRIVACY] PII detected ({pii_types}). Bypassing global Qdrant cache lookup & storage.")
    elif prompt_embedding is None:
        CACHE_EVENTS_COUNTER.labels(result="bypassed_embeddings_disabled").inc()
    else:
        CACHE_EVENTS_COUNTER.labels(result="bypassed_followup").inc()
        print("💬 [MEMORY] Follow-up question with active session history; bypassing global Qdrant cache/RAG.")

    # 3. Trusted System Prompt ONLY (never mix untrusted user turns into the system role)
    if canonical_intent == "financial_policy":
        base_system_context = "You are a universal AI assistant. The user is asking about billing, refunds, or policy. Be precise."
    elif canonical_intent == "technical_support":
        base_system_context = "You are a universal AI technical support assistant. Provide clear troubleshooting advice."
    else:
        base_system_context = "You are a universal, helpful AI assistant. Answer general questions politely and concisely."

    system_context = base_system_context + rag_context

    try:
        intent_confidence = intent_data.get("confidence", 1.0)

        raw_ai_text, execution_source, math_confidence, reason_codes = (
            await model_router.generate_response(
                user_prompt=safe_prompt,
                system_context=system_context,
                has_pii=has_pii,
                confidence_score=intent_confidence,
                gpu_semaphore=gpu_semaphore,
                intent_category=canonical_intent,
                conversation_history=structured_history,
                is_followup=is_followup,
                is_ambiguous=is_ambiguous,
            )
        )

        # Controlled fallback from local inference or provider routing failure — never cache or save to memory
        if execution_source in ("fallback_local_error", "fallback_no_eligible_provider"):
            fallback_data = guardrail.enforce_json_schema(raw_ai_text)
            meta = build_chat_metadata(
                source=execution_source,
                intent_category="error",
                confidence=0.0,
                reason_codes=reason_codes,
                requires_action=False,
                cache_hit=False,
                pii_detected=has_pii,
                pii_types=pii_types,
                audit_enqueued=False,
                status="error",
                trace_id=current_trace_id,
            )
            _finalize_chat_observation(
                start_perf=start_perf,
                trace_id=current_trace_id,
                session_id=request.session_id,
                outcome="error",
                metadata=meta,
            )
            return ChatResponse(response=fallback_data.answer, metadata=meta)

        # --- PASS 2: OUTBOUND GUARDRAIL VALIDATION ---
        with start_span("guardrail.output_check") as out_span:
            structured_data = guardrail.enforce_json_schema(raw_ai_text)
            out_span.set_attribute("guardrail.valid", structured_data.intent_category != "error")

        structured_data.confidence_score = math_confidence

        if structured_data.intent_category == "error":
            meta = build_chat_metadata(
                source="output_guardrail_blocked",
                intent_category="error",
                confidence=0.0,
                reason_codes=["GUARDRAIL_INTERCEPT"],
                requires_action=False,
                cache_hit=False,
                pii_detected=has_pii,
                pii_types=pii_types,
                audit_enqueued=False,
                trace_id=current_trace_id,
            )
            _finalize_chat_observation(
                start_perf=start_perf,
                trace_id=current_trace_id,
                session_id=request.session_id,
                outcome="blocked",
                metadata=meta,
            )
            return ChatResponse(response=structured_data.answer, metadata=meta)

        normalized_category = normalize_intent_category(
            structured_data.intent_category, fallback=canonical_intent
        )

        # --- STAGE 11: SAVE TO REDIS MEMORY ---
        try:
            await append_session_turn(session_key, safe_prompt, structured_data.answer)
        except Exception as mem_err:
            print(f"Redis session memory warning: {mem_err}")

        # 5. Anti-Poison Cache Save with W3C Trace Context propagation
        # Never cache PII prompts or session-dependent follow-up answers in the global cache.
        otel_carrier = inject_trace_context()
        audit_enqueued = False
        try:
            audit_kwargs = {}
            if tenant_ctx is not None:
                audit_kwargs["tenant_id"] = str(tenant_ctx.tenant_id)
                audit_kwargs["user_id"] = str(tenant_ctx.user_id)
            await asyncio.to_thread(
                audit_and_cache_response.delay,
                prompt=safe_prompt,
                prompt_embedding=prompt_embedding,
                response=structured_data.answer,
                category=normalized_category,
                confidence=structured_data.confidence_score,
                reason_codes=reason_codes,
                requires_action=structured_data.requires_action,
                allow_cache=(not has_pii and not bypass_cache_for_followup and prompt_embedding is not None),
                trace_id=current_trace_id,
                _otel_context=otel_carrier,
                **audit_kwargs,
            )
            audit_enqueued = True
            print("⚡ [API] Response generated. Handed cache auditing to background Celery worker.")
        except Exception as celery_err:
            print(f"⚠️ [CELERY] Failed to enqueue audit task (returning response anyway): {celery_err}")

        meta = build_chat_metadata(
            source=execution_source,
            intent_category=normalized_category,
            confidence=structured_data.confidence_score,
            reason_codes=reason_codes,
            requires_action=structured_data.requires_action,
            cache_hit=False,
            pii_detected=has_pii,
            pii_types=pii_types,
            audit_enqueued=audit_enqueued,
            trace_id=current_trace_id,
        )
        _finalize_chat_observation(
            start_perf=start_perf,
            trace_id=current_trace_id,
            session_id=request.session_id,
            outcome="success",
            metadata=meta,
        )
        return ChatResponse(response=structured_data.answer, metadata=meta)

    except Exception as e:
        print(f"Gateway Routing Error: {e}")
        meta = build_chat_metadata(
            source="fallback",
            intent_category="error",
            confidence=0.0,
            reason_codes=["GATEWAY_ERROR"],
            requires_action=False,
            cache_hit=False,
            pii_detected=has_pii,
            pii_types=pii_types,
            audit_enqueued=False,
            status="error",
            trace_id=current_trace_id,
        )
        _finalize_chat_observation(
            start_perf=start_perf,
            trace_id=current_trace_id,
            session_id=request.session_id,
            outcome="error",
            metadata=meta,
        )
        return ChatResponse(
            response="I am currently experiencing inference difficulties. Please try again shortly.",
            metadata=meta,
        )
