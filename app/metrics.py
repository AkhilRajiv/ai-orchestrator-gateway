import threading
import time
from collections import deque
from datetime import datetime, timezone
from typing import Any, Deque, Dict, List
from prometheus_client import Counter, Gauge, Histogram, REGISTRY

# Dedicated module to avoid circular imports between app.main, app.router, and app.observability.
# Each gauge has a single authoritative writer:
# - GPU_* gauges are updated exclusively in app.router.HybridRouter._execute_local.
# - DLQ_SIZE_GAUGE is updated by app.main heartbeat and DLQ mutations.
# - CIRCUIT_BREAKER_STATE_GAUGE is updated when circuit breaker state is inspected/changed.
GPU_ACTIVE_GAUGE = Gauge(
    "orchestrator_gpu_active_tasks",
    "Number of local GPU inference requests currently executing.",
)
GPU_QUEUE_GAUGE = Gauge(
    "orchestrator_gpu_queued_requests",
    "Number of requests currently waiting for the local GPU lock.",
)
GPU_SATURATION_GAUGE = Gauge(
    "orchestrator_gpu_saturation",
    "Is the RTX 4050 actively processing? (1=Busy, 0=Idle)",
)
DLQ_SIZE_GAUGE = Gauge(
    "orchestrator_dlq_size",
    "Number of failed AI responses in the Dead Letter Queue",
)
CIRCUIT_BREAKER_STATE_GAUGE = Gauge(
    "orchestrator_circuit_breaker_state",
    "Groq circuit breaker state (0=CLOSED, 1=HALF-OPEN, 2=OPEN).",
)

REQUEST_COUNTER = Counter(
    "orchestrator_requests_total",
    "Total chat requests processed by outcome and execution source.",
    ["outcome", "source"],
)
CACHE_EVENTS_COUNTER = Counter(
    "orchestrator_cache_events_total",
    "Semantic cache lookup outcomes.",
    ["result"],
)
REQUEST_LATENCY_HISTOGRAM = Histogram(
    "orchestrator_chat_latency_seconds",
    "End-to-end /api/v1/chat processing latency in seconds.",
    ["source"],
    buckets=(0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 30.0),
)
PII_DETECTIONS_COUNTER = Counter(
    "orchestrator_pii_detections_total",
    "Prompts where PII was detected and masked (type-only, no sensitive values).",
    ["pii_type"],
)

# Phase 3.4: Low-cardinality provider-labelled Prometheus metrics (alongside legacy metrics).
PROVIDER_REQUEST_COUNTER = Counter(
    "orchestrator_provider_requests_total",
    "Total LLM provider calls by provider, model, and outcome.",
    ["provider", "model", "outcome"],
)
PROVIDER_ERROR_COUNTER = Counter(
    "orchestrator_provider_errors_total",
    "Total normalized LLM provider errors by provider and error code.",
    ["provider", "error_code"],
)
PROVIDER_LATENCY_HISTOGRAM = Histogram(
    "orchestrator_provider_latency_seconds",
    "Individual LLM provider call latency in seconds.",
    ["provider", "model"],
    buckets=(0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 30.0),
)
PROVIDER_TOKENS_COUNTER = Counter(
    "orchestrator_provider_tokens_total",
    "LLM token usage by provider, model, token type, and estimation flag.",
    ["provider", "model", "token_type", "estimated"],
)
PROVIDER_COST_USD_COUNTER = Counter(
    "orchestrator_provider_cost_usd_total",
    "Estimated LLM spend in USD (recorded ONLY when pricing is known; never fabricated).",
    ["provider", "model"],
)
PROVIDER_BREAKER_STATE_GAUGE = Gauge(
    "orchestrator_provider_circuit_breaker_state",
    "Per-provider circuit breaker state (0=CLOSED, 1=HALF-OPEN, 2=OPEN).",
    ["provider"],
)

PROCESS_START_TIME = time.time()
CIRCUIT_BREAKER_STATE_CODES = {
    "CLOSED": 0,
    "HALF-OPEN": 1,
    "OPEN": 2,
}

# Bounded in-memory ring buffer for recent non-PII gateway trace metadata.
# Explicitly non-durable across process restarts (reported as such in API responses).
_RECENT_LOCK = threading.Lock()
_RECENT_TRACES: Deque[Dict[str, Any]] = deque(maxlen=50)

# Last observed runtime status for Groq Cloud (avoids polling Groq just to render a UI badge).
_GROQ_STATUS_LOCK = threading.Lock()
_GROQ_RUNTIME_STATUS: Dict[str, Any] = {
    "status": "unverified",
    "detail": "No live Groq completion attempted yet in this process.",
    "last_checked_at": None,
}


# Per-provider last-observed runtime status (zero polling, never logs secrets).
_PROVIDER_STATUS_LOCK = threading.Lock()
_PROVIDER_RUNTIME_STATUS: Dict[str, Dict[str, Any]] = {}


def record_groq_runtime_status(status: str, detail: str) -> None:
    """Records the outcome of an actual Groq request (never logs secrets)."""
    now_iso = datetime.now(timezone.utc).isoformat()
    safe_detail = detail[:200]
    with _GROQ_STATUS_LOCK:
        _GROQ_RUNTIME_STATUS.update({
            "status": status,
            "detail": safe_detail,
            "last_checked_at": now_iso,
        })
    with _PROVIDER_STATUS_LOCK:
        _PROVIDER_RUNTIME_STATUS["groq"] = {
            "status": status,
            "detail": safe_detail,
            "last_checked_at": now_iso,
        }


def get_groq_runtime_status() -> Dict[str, Any]:
    with _GROQ_STATUS_LOCK:
        return dict(_GROQ_RUNTIME_STATUS)


def reset_groq_runtime_status() -> None:
    """Test helper to reset runtime Groq status."""
    with _GROQ_STATUS_LOCK:
        _GROQ_RUNTIME_STATUS.update({
            "status": "unverified",
            "detail": "No live Groq completion attempted yet in this process.",
            "last_checked_at": None,
        })
    with _PROVIDER_STATUS_LOCK:
        _PROVIDER_RUNTIME_STATUS.pop("groq", None)


def record_provider_runtime_status(provider_id: str, status: str, detail: str) -> None:
    """Records last observed non-secret runtime outcome for any provider."""
    pid = (provider_id or "unknown").strip().lower()
    if pid == "groq":
        record_groq_runtime_status(status, detail)
        return
    with _PROVIDER_STATUS_LOCK:
        _PROVIDER_RUNTIME_STATUS[pid] = {
            "status": status,
            "detail": (detail or "")[:200],
            "last_checked_at": datetime.now(timezone.utc).isoformat(),
        }


def get_provider_runtime_status(provider_id: str) -> Dict[str, Any]:
    pid = (provider_id or "unknown").strip().lower()
    with _PROVIDER_STATUS_LOCK:
        entry = _PROVIDER_RUNTIME_STATUS.get(pid)
    if entry is not None:
        return dict(entry)
    return {
        "status": "unverified",
        "detail": f"No live completion attempted yet for '{pid}' in this process.",
        "last_checked_at": None,
    }


def get_all_provider_runtime_statuses() -> Dict[str, Dict[str, Any]]:
    with _PROVIDER_STATUS_LOCK:
        return {pid: dict(info) for pid, info in _PROVIDER_RUNTIME_STATUS.items()}


def reset_provider_runtime_statuses() -> None:
    """Test helper to clear all per-provider runtime statuses (including Groq)."""
    with _PROVIDER_STATUS_LOCK:
        _PROVIDER_RUNTIME_STATUS.clear()
    reset_groq_runtime_status()


def record_circuit_breaker_metric(state: str) -> int:
    code = CIRCUIT_BREAKER_STATE_CODES.get(state, 0)
    CIRCUIT_BREAKER_STATE_GAUGE.set(code)
    PROVIDER_BREAKER_STATE_GAUGE.labels(provider="groq").set(code)
    return code


def record_provider_circuit_breaker_metric(provider_id: str, state: str) -> int:
    """Records labelled breaker state; mirrors to legacy unlabeled gauge ONLY for 'groq'."""
    pid = (provider_id or "unknown").strip().lower()
    code = CIRCUIT_BREAKER_STATE_CODES.get(state, 0)
    PROVIDER_BREAKER_STATE_GAUGE.labels(provider=pid).set(code)
    if pid == "groq":
        CIRCUIT_BREAKER_STATE_GAUGE.set(code)
    return code


def record_provider_inference_metrics(
    *,
    provider_id: str,
    model: str,
    outcome: str,
    latency_seconds: float,
    usage: Any = None,
    error_code: str | None = None,
) -> None:
    """Records low-cardinality provider metrics without fabricating missing costs."""
    pid = (provider_id or "unknown").strip().lower()
    mod = (model or "unknown").strip()[:96]
    safe_latency = max(0.0, float(latency_seconds))
    PROVIDER_REQUEST_COUNTER.labels(provider=pid, model=mod, outcome=outcome).inc()
    PROVIDER_LATENCY_HISTOGRAM.labels(provider=pid, model=mod).observe(safe_latency)
    if error_code:
        PROVIDER_ERROR_COUNTER.labels(provider=pid, error_code=str(error_code)).inc()
    if usage is not None:
        est_flag = "true" if bool(getattr(usage, "estimated", False)) else "false"
        prompt_t = int(getattr(usage, "prompt_tokens", 0) or 0)
        comp_t = int(getattr(usage, "completion_tokens", 0) or 0)
        cached_t = int(getattr(usage, "cached_tokens", 0) or 0)
        if prompt_t > 0:
            PROVIDER_TOKENS_COUNTER.labels(
                provider=pid, model=mod, token_type="prompt", estimated=est_flag
            ).inc(prompt_t)
        if comp_t > 0:
            PROVIDER_TOKENS_COUNTER.labels(
                provider=pid, model=mod, token_type="completion", estimated=est_flag
            ).inc(comp_t)
        if cached_t > 0:
            PROVIDER_TOKENS_COUNTER.labels(
                provider=pid, model=mod, token_type="cached", estimated=est_flag
            ).inc(cached_t)
        est_cost = getattr(usage, "estimated_cost_usd", None)
        if est_cost is not None:
            cost_float = float(est_cost)
            if cost_float > 0.0:
                PROVIDER_COST_USD_COUNTER.labels(provider=pid, model=mod).inc(cost_float)


def record_chat_metrics(
    *,
    trace_id: str,
    outcome: str,
    source: str,
    intent_category: str,
    cache_hit: bool,
    pii_detected: bool,
    pii_types: List[str],
    latency_seconds: float,
    confidence: float,
    reason_codes: List[str],
) -> None:
    """Records Prometheus metrics and non-PII recent trace metadata for one chat request."""
    safe_latency = max(0.0, float(latency_seconds))
    REQUEST_COUNTER.labels(outcome=outcome, source=source).inc()
    REQUEST_LATENCY_HISTOGRAM.labels(source=source).observe(safe_latency)
    for pii_type in pii_types:
        PII_DETECTIONS_COUNTER.labels(pii_type=pii_type).inc()

    entry = {
        "trace_id": trace_id,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "outcome": outcome,
        "source": source,
        "intent_category": intent_category,
        "cache_hit": bool(cache_hit),
        "pii_detected": bool(pii_detected),
        "latency_ms": round(safe_latency * 1000.0, 2),
        "confidence": round(float(confidence), 4),
        "reason_codes": list(reason_codes),
    }
    with _RECENT_LOCK:
        _RECENT_TRACES.appendleft(entry)


def get_recent_traces(limit: int = 20) -> List[Dict[str, Any]]:
    bounded = max(1, min(50, int(limit)))
    with _RECENT_LOCK:
        return list(_RECENT_TRACES)[:bounded]


def clear_recent_traces() -> None:
    """Test helper to clear the in-memory recent trace buffer."""
    with _RECENT_LOCK:
        _RECENT_TRACES.clear()


def _bucket_source_group(source: str) -> str:
    if source.startswith("local_rtx_4050"):
        return "local_gpu"
    if source.startswith("groq_cloud") or source.startswith("provider:groq"):
        return "groq_cloud"
    if source.startswith("provider:"):
        return "cloud_provider"
    if source == "qdrant_semantic_cache":
        return "semantic_cache"
    if source in ("input_guardrail", "output_guardrail_blocked"):
        return "guardrail"
    return "fallback"


def read_prometheus_metrics() -> Dict[str, Any]:
    """
    Reads the authoritative Prometheus registry directly (no duplicate counters).
    """
    total_requests = 0
    successful_requests = 0
    failed_requests = 0
    blocked_requests = 0
    routing_by_source: Dict[str, int] = {}
    routing_groups: Dict[str, int] = {
        "local_gpu": 0,
        "groq_cloud": 0,
        "semantic_cache": 0,
        "guardrail": 0,
        "fallback": 0,
    }
    cache_events: Dict[str, int] = {
        "hit": 0,
        "miss": 0,
        "rag_near_miss": 0,
        "bypassed_pii": 0,
        "bypassed_blocked": 0,
    }
    pii_detections: Dict[str, int] = {}
    latency_sum = 0.0
    latency_count = 0.0
    latency_by_source_sum: Dict[str, float] = {}
    latency_by_source_count: Dict[str, float] = {}
    gpu_active = 0.0
    gpu_queued = 0.0
    gpu_saturation = 0.0
    dlq_size = 0.0
    breaker_code = 0.0
    prov_requests: Dict[str, Dict[str, int]] = {}
    prov_errors: Dict[str, Dict[str, int]] = {}
    prov_tokens: Dict[str, Dict[str, int]] = {}
    prov_cost_usd: Dict[str, Dict[str, float]] = {}
    prov_latency_sum: Dict[str, float] = {}
    prov_latency_count: Dict[str, float] = {}
    prov_breaker_codes: Dict[str, int] = {}

    for metric in REGISTRY.collect():
        if metric.name == "orchestrator_requests":
            for s in metric.samples:
                if s.name != "orchestrator_requests_total":
                    continue
                val = int(round(s.value))
                outcome = s.labels.get("outcome", "unknown")
                source = s.labels.get("source", "unknown")
                total_requests += val
                if outcome == "success":
                    successful_requests += val
                elif outcome == "blocked":
                    blocked_requests += val
                else:
                    failed_requests += val
                routing_by_source[source] = routing_by_source.get(source, 0) + val
                grp = _bucket_source_group(source)
                routing_groups[grp] = routing_groups.get(grp, 0) + val

        elif metric.name == "orchestrator_cache_events":
            for s in metric.samples:
                if s.name != "orchestrator_cache_events_total":
                    continue
                result = s.labels.get("result", "unknown")
                cache_events[result] = cache_events.get(result, 0) + int(round(s.value))

        elif metric.name == "orchestrator_chat_latency_seconds":
            for s in metric.samples:
                src = s.labels.get("source", "unknown")
                if s.name == "orchestrator_chat_latency_seconds_sum":
                    latency_sum += s.value
                    latency_by_source_sum[src] = latency_by_source_sum.get(src, 0.0) + s.value
                elif s.name == "orchestrator_chat_latency_seconds_count":
                    latency_count += s.value
                    latency_by_source_count[src] = latency_by_source_count.get(src, 0.0) + s.value

        elif metric.name == "orchestrator_pii_detections":
            for s in metric.samples:
                if s.name != "orchestrator_pii_detections_total":
                    continue
                ptype = s.labels.get("pii_type", "UNKNOWN")
                pii_detections[ptype] = pii_detections.get(ptype, 0) + int(round(s.value))

        elif metric.name == "orchestrator_gpu_active_tasks":
            for s in metric.samples:
                gpu_active = float(s.value)
        elif metric.name == "orchestrator_gpu_queued_requests":
            for s in metric.samples:
                gpu_queued = float(s.value)
        elif metric.name == "orchestrator_gpu_saturation":
            for s in metric.samples:
                gpu_saturation = float(s.value)
        elif metric.name == "orchestrator_dlq_size":
            for s in metric.samples:
                dlq_size = float(s.value)
        elif metric.name == "orchestrator_circuit_breaker_state":
            for s in metric.samples:
                breaker_code = float(s.value)

        elif metric.name == "orchestrator_provider_requests":
            for s in metric.samples:
                if s.name != "orchestrator_provider_requests_total":
                    continue
                pid = s.labels.get("provider", "unknown")
                outcome = s.labels.get("outcome", "unknown")
                bucket = prov_requests.setdefault(pid, {})
                bucket[outcome] = bucket.get(outcome, 0) + int(round(s.value))

        elif metric.name == "orchestrator_provider_errors":
            for s in metric.samples:
                if s.name != "orchestrator_provider_errors_total":
                    continue
                pid = s.labels.get("provider", "unknown")
                code = s.labels.get("error_code", "unknown")
                bucket = prov_errors.setdefault(pid, {})
                bucket[code] = bucket.get(code, 0) + int(round(s.value))

        elif metric.name == "orchestrator_provider_tokens":
            for s in metric.samples:
                if s.name != "orchestrator_provider_tokens_total":
                    continue
                pid = s.labels.get("provider", "unknown")
                ttype = s.labels.get("token_type", "unknown")
                est = s.labels.get("estimated", "false")
                key = f"{ttype}_estimated" if est == "true" else ttype
                bucket = prov_tokens.setdefault(pid, {})
                bucket[key] = bucket.get(key, 0) + int(round(s.value))

        elif metric.name == "orchestrator_provider_cost_usd":
            for s in metric.samples:
                if s.name != "orchestrator_provider_cost_usd_total":
                    continue
                pid = s.labels.get("provider", "unknown")
                mod = s.labels.get("model", "unknown")
                bucket = prov_cost_usd.setdefault(pid, {})
                bucket[mod] = round(bucket.get(mod, 0.0) + float(s.value), 8)

        elif metric.name == "orchestrator_provider_latency_seconds":
            for s in metric.samples:
                pid = s.labels.get("provider", "unknown")
                if s.name == "orchestrator_provider_latency_seconds_sum":
                    prov_latency_sum[pid] = prov_latency_sum.get(pid, 0.0) + s.value
                elif s.name == "orchestrator_provider_latency_seconds_count":
                    prov_latency_count[pid] = prov_latency_count.get(pid, 0.0) + s.value

        elif metric.name == "orchestrator_provider_circuit_breaker_state":
            for s in metric.samples:
                pid = s.labels.get("provider", "unknown")
                prov_breaker_codes[pid] = int(round(s.value))

    uptime_seconds = max(0.001, time.time() - PROCESS_START_TIME)
    avg_latency_ms = round((latency_sum / latency_count) * 1000.0, 2) if latency_count > 0 else 0.0
    latency_by_source_ms = {
        src: round((latency_by_source_sum[src] / cnt) * 1000.0, 2)
        for src, cnt in latency_by_source_count.items()
        if cnt > 0
    }

    cache_hits = cache_events.get("hit", 0)
    cache_misses = cache_events.get("miss", 0) + cache_events.get("rag_near_miss", 0)
    cache_eligible = cache_hits + cache_misses
    cache_hit_ratio = round(cache_hits / cache_eligible, 4) if cache_eligible > 0 else 0.0

    code_to_state = {0: "CLOSED", 1: "HALF-OPEN", 2: "OPEN"}
    recent = get_recent_traces(20)
    recent_avg_ms = (
        round(sum(t["latency_ms"] for t in recent) / len(recent), 2) if recent else 0.0
    )
    provider_latency_avg_ms = {
        pid: round((prov_latency_sum[pid] / cnt) * 1000.0, 2)
        for pid, cnt in prov_latency_count.items()
        if cnt > 0
    }
    provider_breaker_states = {
        pid: code_to_state.get(code, "UNKNOWN")
        for pid, code in prov_breaker_codes.items()
    }

    return {
        "uptime_seconds": round(uptime_seconds, 2),
        "requests": {
            "total": total_requests,
            "successful": successful_requests,
            "failed": failed_requests,
            "blocked": blocked_requests,
            "avg_throughput_rps": round(total_requests / uptime_seconds, 4),
            "throughput_unit": "requests_per_second_since_start",
        },
        "cache": {
            "hits": cache_hits,
            "misses": cache_events.get("miss", 0),
            "rag_near_misses": cache_events.get("rag_near_miss", 0),
            "bypassed_pii": cache_events.get("bypassed_pii", 0),
            "bypassed_followup": cache_events.get("bypassed_followup", 0),
            "bypassed_blocked": cache_events.get("bypassed_blocked", 0),
            "hit_ratio": cache_hit_ratio,
        },
        "latency": {
            "avg_ms": avg_latency_ms,
            "recent_avg_ms": recent_avg_ms,
            "sample_count": int(round(latency_count)),
            "by_source_ms": latency_by_source_ms,
            "unit": "milliseconds",
        },
        "routing": {
            "by_group": routing_groups,
            "by_source": routing_by_source,
        },
        "gpu": {
            "active_tasks": int(round(gpu_active)),
            "queued_requests": int(round(gpu_queued)),
            "saturated": bool(gpu_saturation >= 1.0),
            "saturation_value": gpu_saturation,
        },
        "circuit_breaker": {
            "state": code_to_state.get(int(round(breaker_code)), "UNKNOWN"),
            "state_code": int(round(breaker_code)),
        },
        "providers": {
            "requests": prov_requests,
            "errors": prov_errors,
            "tokens": prov_tokens,
            "cost_usd": prov_cost_usd,
            "latency_avg_ms": provider_latency_avg_ms,
            "circuit_breaker_states": provider_breaker_states,
            "runtime_status": get_all_provider_runtime_statuses(),
        },
        "dlq_size": int(round(dlq_size)),
        "pii_detections_by_type": pii_detections,
        "recent_traces": recent,
        "recent_traces_storage": "in_memory_process_window",
    }
