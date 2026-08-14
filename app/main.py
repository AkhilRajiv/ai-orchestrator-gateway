import os
from dotenv import load_dotenv

# --- 0. FORCE SYSTEM ENVIRONMENT LOCK ---
# Must happen before any other imports so Hugging Face respects the D: drive rule
load_dotenv()
print(f"🔒 Gateway Storage Lock: Routing all AI models to: {os.environ.get('HF_HOME')}")

# V4 UPGRADE: Import both input and output guardrails
from app.guardrail import input_guardrail, guardrail
import time
import asyncio 
from uuid import uuid4
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from fastapi.middleware.cors import CORSMiddleware # <--- ADDED CORS IMPORT
from prometheus_fastapi_instrumentator import Instrumentator
from prometheus_client import Gauge
import redis.asyncio as redis
from app.config import settings
from app.schemas import ChatRequest, ChatResponse
from app.nlp import mask_pii, classifier
from app.cache import vector_cache
from app.local_ml import LocalInferenceEngine 
from app.router import HybridRouter
from app.tasks import audit_and_cache_response

app = FastAPI(
    title=settings.PROJECT_NAME,
    version=settings.VERSION,
    description="Universal AI Response Orchestrator Gateway (Hybrid Edition)"
)

# --- ADDED: CORS MIDDLEWARE FOR REACT FRONTEND ---
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173"], 
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

Instrumentator().instrument(app).expose(app)

# --- V4 CUSTOM METRICS ---
GPU_SATURATION_GAUGE = Gauge('orchestrator_gpu_saturation', 'Is the RTX 4050 actively processing? (1=Busy, 0=Idle)')
DLQ_SIZE_GAUGE = Gauge('orchestrator_dlq_size', 'Number of failed AI responses in the Dead Letter Queue')
background_tasks = set()

@app.on_event("startup")
async def start_metrics_heartbeat():
    """Background task to continuously update custom metrics every second."""
    async def update_gauges():
        print("💓 Metrics Heartbeat Started!") 
        while True:
            active_gpu_tasks = settings.SEMAPHORE_LIMIT - gpu_semaphore._value
            GPU_SATURATION_GAUGE.set(active_gpu_tasks)
            try:
                dlq_len = await redis_client.llen("dead_letter_queue")
                DLQ_SIZE_GAUGE.set(dlq_len)
            except Exception:
                pass
            await asyncio.sleep(1) 
    task = asyncio.create_task(update_gauges())
    background_tasks.add(task)

redis_client = redis.from_url(settings.REDIS_URL, decode_responses=True)

# --- 1. BOOT THE BRAIN ---
print("\n⏳ Gateway Starting: Loading AI Model into RTX 4050 VRAM...")
local_llm = LocalInferenceEngine()
model_router = HybridRouter(local_llm, redis_client) 

# --- 2. VRAM CONCURRENCY LOCK ---
gpu_semaphore = asyncio.Semaphore(settings.SEMAPHORE_LIMIT) 

# --- STAGE 1: Defense Middleware ---
@app.middleware("http")
async def gateway_defense_middleware(request: Request, call_next):
    client_ip = request.client.host
    redis_key = f"rate_limit:{client_ip}"
    try:
        request_count = await redis_client.incr(redis_key)
        if request_count == 1:
            await redis_client.expire(redis_key, 60)
        if request_count > settings.RATE_LIMIT_PER_MINUTE:
            return JSONResponse(status_code=429, content={"detail": "Rate limit exceeded."})
    except Exception as e:
        print(f"Redis warning: {e}")

    trace_id = str(uuid4())
    request.state.trace_id = trace_id
    start_time = time.perf_counter()
    response = await call_next(request)
    process_time = time.perf_counter() - start_time
    response.headers["X-Trace-Id"] = trace_id
    response.headers["X-Process-Time-Sec"] = str(round(process_time, 4))
    return response

@app.get("/health")
async def health_check():
    return {"status": "alive", "version": settings.VERSION}

@app.get("/ready")
async def readiness_check():
    try:
        vector_cache.client.get_collections()
        qdrant_status = "connected"
    except:
        qdrant_status = "disconnected"
    return {
        "status": "ready", 
        "redis": "connected", 
        "qdrant": qdrant_status, 
        "gpu_device": local_llm.device,
        "gpu_is_busy": gpu_semaphore.locked()
    }

# --- STAGE 2, 3, 4, 8 & 11: The Ultimate Enterprise Pipeline ---
@app.post(f"{settings.API_V1_STR}/chat", response_model=ChatResponse)
async def chat_endpoint(request: ChatRequest, fast_req: Request):
    current_trace_id = getattr(fast_req.state, "trace_id", "unknown")
    
    # --- PASS 1: INBOUND SECURITY GUARDRAIL ---
    # Block prompt injections before wasting compute cycles
    is_safe_input, input_violations = input_guardrail.verify_input(request.prompt)
    if not is_safe_input:
        print(f"🛑 [GUARDRAIL] Blocked inbound request: {input_violations}")
        return ChatResponse(
            response="Request blocked due to security policy violation.",
            metadata={
                "source": "input_guardrail",
                "intent_category": "security_violation",
                "confidence": 0.0,
                "reason_codes": input_violations,
                "requires_action": False,
                "cache_hit": False,
                "trace_id": current_trace_id
            }
        )

    # 1. Scrub PII & Classify Intent
    safe_prompt = mask_pii(request.prompt)
    intent_data = classifier.classify(safe_prompt)
    prompt_embedding = classifier.model.encode([safe_prompt])[0].tolist()
    
    # --- V4 UPGRADE: THREE-TIER SEMANTIC ROUTER ---
    NEAR_MISS_THRESHOLD = 0.75
    EXACT_MATCH_THRESHOLD = settings.CACHE_SIMILARITY_THRESHOLD 
    
    cached_result = vector_cache.search_cache(
        query_embedding=prompt_embedding,
        threshold=NEAR_MISS_THRESHOLD
    )
    
    rag_context = ""
    
    if cached_result:
        hit_score = cached_result["score"]
        hit_payload = cached_result["payload"]
        
        # TIER 1: Exact Match (Bypass Inference)
        if hit_score >= EXACT_MATCH_THRESHOLD:
            print(f"🎯 [CACHE] Exact match found (Score: {hit_score:.4f}). Bypassing GPU.")
            return ChatResponse(
                response=hit_payload["response"],
                metadata={
                    "source": "qdrant_semantic_cache",
                    "intent_category": intent_data["category"],
                    "cache_hit": True,
                    "trace_id": current_trace_id
                }
            )
        
        # TIER 2: Near-Miss RAG Injection
        else:
            print(f"🧠 [RAG] Near-miss found (Score: {hit_score:.4f}). Injecting historical context to ground the AI.")
            rag_context = (
                "\n\n[RETRIEVED KNOWLEDGE BASE]:\n"
                "Use the following verified historical data to ground your answer. Do not contradict this information:\n"
                f"{hit_payload['response']}\n\n"
            )
    
    # 3. Dynamic Prompting
    if intent_data["category"] == "financial_policy":
        base_system_context = "You are a universal AI assistant. The user is asking about billing, refunds, or policy. Be precise."
    elif intent_data["category"] == "technical_support":
        base_system_context = "You are a universal AI technical support assistant. Provide clear troubleshooting advice."
    else:
        base_system_context = "You are a universal, helpful AI assistant. Answer general questions politely."

    # --- STAGE 11: REDIS SESSION MEMORY INJECTION ---
    session_key = f"session:{request.session_id}"
    previous_history = await redis_client.lrange(session_key, 0, 4) 
    
    history_context = ""
    if previous_history:
        history_context = "Here is our recent conversation history for context:\n" + "\n".join(previous_history) + "\n\n"

    # Merge Memory + RAG Data + Base Instructions
    system_context = history_context + rag_context + base_system_context

    try:
        has_pii = safe_prompt != request.prompt
        intent_confidence = intent_data.get("confidence", 1.0)
        
        # --- STAGE 8 & V4 DECISION ENGINE ---
        raw_ai_text, execution_source, math_confidence, reason_codes = await model_router.generate_response(
            user_prompt=safe_prompt,
            system_context=system_context,
            has_pii=has_pii,
            confidence_score=intent_confidence, 
            gpu_semaphore=gpu_semaphore,
            intent_category=intent_data["category"]
        )

        # --- PASS 2: OUTBOUND GUARDRAIL VALIDATION ---
        structured_data = guardrail.enforce_json_schema(raw_ai_text)
        
        # --- V4 OVERRIDE: STRIP THE LLM OF SELF-JUDGMENT ---
        structured_data.confidence_score = math_confidence
        
        # --- V4 UPGRADE: GUARDRAIL ERROR CATCH ---
        # If the guardrail triggered a fallback state, skip caching and memory!
        if structured_data.intent_category == "error":
            return ChatResponse(
                response=structured_data.answer,
                metadata={
                    "source": "output_guardrail_blocked",
                    "intent_category": "error",
                    "confidence": 0.0,
                    "reason_codes": ["GUARDRAIL_INTERCEPT"],
                    "requires_action": False,
                    "cache_hit": False,
                    "trace_id": current_trace_id
                }
            )
        
        # --- STAGE 11: SAVE TO REDIS MEMORY ---
        await redis_client.rpush(session_key, f"User: {safe_prompt}")
        await redis_client.rpush(session_key, f"AI: {structured_data.answer}")
        await redis_client.ltrim(session_key, -10, -1) 
        await redis_client.expire(session_key, 3600) 
        
        # 5. Anti-Poison Cache Save (Protected by REAL math)
        audit_and_cache_response.delay(
            prompt=safe_prompt,
            prompt_embedding=prompt_embedding,
            response=structured_data.answer,
            category=structured_data.intent_category,
            confidence=structured_data.confidence_score,
            reason_codes=reason_codes
        )
        print("⚡ [API] Response generated. Handed cache auditing to background Celery worker.")
        
        return ChatResponse(
            response=structured_data.answer,
            metadata={
                "source": execution_source,
                "intent_category": structured_data.intent_category,
                "confidence": structured_data.confidence_score,
                "reason_codes": reason_codes,
                "requires_action": structured_data.requires_action,
                "cache_hit": False,
                "trace_id": current_trace_id
            }
        )
        
    except Exception as e:
        print(f"Gateway Routing Error: {e}")
        return ChatResponse(
            response="I am currently experiencing inference difficulties. Please try again shortly.",
            metadata={
                "source": "fallback", 
                "intent_category": "error",
                "status": "error", 
                "trace_id": current_trace_id
            }
        )