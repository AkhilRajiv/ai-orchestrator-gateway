import json
import time
import redis
from celery import Celery
from app.cache import vector_cache
from app.config import settings

# Initialize Celery
celery_app = Celery(
    "orchestrator_tasks",
    broker=settings.REDIS_URL,
    backend=settings.REDIS_URL
)

# Celery workers run synchronously by default, so we use a standard Redis client here
sync_redis = redis.from_url(settings.REDIS_URL, decode_responses=True)

@celery_app.task(name="audit_and_cache_response")
def audit_and_cache_response(prompt: str, prompt_embedding: list, response: str, category: str, confidence: float, reason_codes: list):
    """
    Background worker that handles Cache Auditing AND the Stage 11 Optimization Flywheel.
    """
    # 1. The Cache Audit (Success Path)
    if confidence >= 0.75 and "STRUCTURAL_FAILURE" not in reason_codes:
        vector_cache.store_in_cache(
            prompt=prompt,
            embedding=prompt_embedding,
            response=response,
            category=category,
            confidence=confidence
        )
        print(f"✅ [CELERY WORKER] Audit passed. Memorized answer in Qdrant (Score: {confidence}).")
        
    # 2. The Optimization Flywheel (Failure Path)
    else:
        # Increment our analytical failure counters
        for reason in reason_codes:
            # Global failure count
            sync_redis.hincrby("analytics:failure_taxonomy", reason, 1)
            # Category-specific failure count
            sync_redis.hincrby(f"analytics:failures_by_category:{category}", reason, 1)

        # Push the exact failed prompt to the Dead Letter Queue for future debugging
        dlq_payload = {
            "timestamp": time.time(),
            "category": category,
            "prompt": prompt,
            "reasons": reason_codes,
            "confidence": confidence
        }
        sync_redis.lpush("dead_letter_queue", json.dumps(dlq_payload))
        
        print(f"🛑 [CELERY WORKER] Audit failed. Bypassed Cache. Logged {reason_codes} to Dead Letter Queue & Analytics Flywheel.")