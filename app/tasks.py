import json
from typing import Dict, List, Optional
import redis
from celery import Celery
from app.cache import vector_cache
from app.config import settings
from app.database import audit_store
from app.dlq import _UPDATE_EXACT_LUA, build_dlq_record
from app.tracing import configure_tracing, extract_trace_context, start_span

# Initialize OpenTelemetry SDK in the Celery worker process so propagated spans are exported
configure_tracing()

# Initialize Celery
celery_app = Celery(
    "orchestrator_tasks",
    broker=settings.REDIS_URL,
    backend=settings.REDIS_URL,
)

# Celery workers run synchronously by default; lazily initialize Redis client so imports perform zero I/O.
_sync_redis_client = None


def get_sync_redis():
    global _sync_redis_client
    if _sync_redis_client is None:
        _sync_redis_client = redis.from_url(settings.REDIS_URL, decode_responses=True)
    return _sync_redis_client


class _LazySyncRedisProxy:
    def __getattr__(self, name: str):
        return getattr(get_sync_redis(), name)


sync_redis = _LazySyncRedisProxy()


@celery_app.task(name="audit_and_cache_response")
def audit_and_cache_response(
    prompt: str,
    prompt_embedding: list | None,
    response: str,
    category: str,
    confidence: float,
    reason_codes: list,
    requires_action: bool = False,
    allow_cache: bool = True,
    trace_id: Optional[str] = None,
    task_id: Optional[str] = None,
    tenant_id: Optional[str] = None,
    user_id: Optional[str] = None,
    conversation_id: Optional[str] = None,
    _otel_context: Optional[Dict[str, str]] = None,
):
    """
    Background worker that handles Cache Auditing AND the Stage 11 Optimization Flywheel.
    PII-containing prompts (allow_cache=False) are never written to the global semantic cache
    and never store raw prompt content in Redis DLQ records.
    """
    parent_ctx = extract_trace_context(_otel_context)
    passed_quality = confidence >= 0.75 and "STRUCTURAL_FAILURE" not in reason_codes

    with start_span(
        "celery.audit_and_cache_response",
        attributes={
            "orchestrator.trace_id": trace_id or "",
            "orchestrator.intent_category": category,
            "orchestrator.confidence": float(confidence),
            "orchestrator.allow_cache": bool(allow_cache),
            "orchestrator.passed_quality": bool(passed_quality),
        },
        context=parent_ctx,
    ):
        # 1. The Cache Audit (Success Path)
        if passed_quality and allow_cache and prompt_embedding is not None:
            store_kwargs = {}
            if tenant_id is not None:
                store_kwargs["tenant_id"] = tenant_id
            if user_id is not None:
                store_kwargs["user_id"] = user_id
            if conversation_id is not None:
                store_kwargs["conversation_id"] = conversation_id
            vector_cache.store_in_cache(
                prompt=prompt,
                embedding=prompt_embedding,
                response=response,
                category=category,
                confidence=confidence,
                requires_action=requires_action,
                reason_codes=reason_codes,
                **store_kwargs,
            )
            print(f"✅ [CELERY WORKER] Audit passed. Memorized answer in Qdrant (Score: {confidence}).")
            return {"status": "cached", "task_id": task_id}

        if passed_quality and not allow_cache:
            print(f"🔒 [CELERY WORKER] PII prompt passed audit (Score: {confidence}); skipped global Qdrant cache.")
            return {"status": "skipped_pii_cache", "task_id": task_id}

        if passed_quality and prompt_embedding is None:
            return {"status": "skipped_no_embedding", "task_id": task_id}

        # 2. The Optimization Flywheel (Failure Path)
        safe_reasons: List[str] = [str(r) for r in (reason_codes or [])]
        for reason in safe_reasons:
            sync_redis.hincrby("analytics:failure_taxonomy", reason, 1)
            sync_redis.hincrby(f"analytics:failures_by_category:{category}", reason, 1)

        dlq_record = build_dlq_record(
            category=category,
            reasons=safe_reasons,
            confidence=confidence,
            prompt=prompt,
            prompt_embedding=prompt_embedding,
            response=response,
            requires_action=requires_action,
            trace_id=trace_id,
            pii_detected=not allow_cache,
            allow_cache=allow_cache,
            task_id=task_id,
            tenant_id=tenant_id,
            user_id=user_id,
        )

        if task_id:
            # Retried task failed again: replace existing entry in-place instead of duplicating
            # and clear the retry lock so an operator can inspect/delete/retry once cooled down.
            updated_existing = False
            for existing_raw in sync_redis.lrange(settings.DLQ_REDIS_KEY, 0, -1):
                try:
                    existing_obj = json.loads(existing_raw)
                except Exception:
                    continue
                if isinstance(existing_obj, dict) and existing_obj.get("task_id") == task_id:
                    existing_obj["status"] = "retry_failed"
                    existing_obj["last_error"] = f"Audit retry failed quality gate ({safe_reasons})"
                    updated = sync_redis.eval(
                        _UPDATE_EXACT_LUA,
                        1,
                        settings.DLQ_REDIS_KEY,
                        existing_raw,
                        json.dumps(existing_obj),
                    )
                    if updated:
                        updated_existing = True
                    break
            if not updated_existing:
                sync_redis.lpush(settings.DLQ_REDIS_KEY, json.dumps(dlq_record))
            sync_redis.delete(f"{settings.DLQ_REDIS_KEY}:retry_lock:{task_id}")
        else:
            sync_redis.lpush(settings.DLQ_REDIS_KEY, json.dumps(dlq_record))

        audit_store.record_dlq_event(
            task_id=dlq_record["task_id"],
            trace_id=trace_id,
            category=category,
            error_category=dlq_record["error_category"],
            action="enqueued",
            retry_count=0,
            confidence=confidence,
            reasons=safe_reasons,
        )

        print(
            f"🛑 [CELERY WORKER] Audit failed. Logged {dlq_record['task_id']} "
            f"({safe_reasons}) to Dead Letter Queue & Analytics Flywheel."
        )
        return {"status": "dlq_enqueued", "task_id": dlq_record["task_id"]}