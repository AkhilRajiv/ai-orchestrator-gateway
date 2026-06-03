import time
import asyncio 
from uuid import uuid4
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
import redis.asyncio as redis
from groq import AsyncGroq
from app.config import settings
from app.schemas import ChatRequest, ChatResponse
from app.nlp import mask_pii, classifier
from app.cache import vector_cache

app = FastAPI(
    title=settings.PROJECT_NAME,
    version=settings.VERSION,
    description="Universal AI Response Orchestrator Gateway"
)

redis_client = redis.from_url(settings.REDIS_URL, decode_responses=True)
groq_client = AsyncGroq(api_key=settings.GROQ_API_KEY)

# --- 2. THE VRAM CONCURRENCY LOCK ---
# This ensures only X heavy AI generation happens at a time (controlled by config).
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

    return {"status": "ready", "redis": "connected", "qdrant": qdrant_status}

# --- STAGE 2, 3 & 4: Ingestion, Cache & Orchestration ---

@app.post(f"{settings.API_V1_STR}/chat", response_model=ChatResponse)
async def chat_endpoint(request: ChatRequest, fast_req: Request):
    current_trace_id = getattr(fast_req.state, "trace_id", "unknown")
    
    safe_prompt = mask_pii(request.prompt)
    intent_data = classifier.classify(safe_prompt)
    prompt_embedding = classifier.model.encode([safe_prompt])[0].tolist()
    
    # --- STAGE 3: SEMANTIC CACHE LOOKUP (Updated with config threshold) ---
    cached_result = vector_cache.search_cache(
        query_embedding=prompt_embedding,
        threshold=settings.CACHE_SIMILARITY_THRESHOLD
    )
    
    if cached_result:
        return ChatResponse(
            response=cached_result["response"],
            metadata={
                "source": "qdrant_semantic_cache",
                "intent_category": intent_data["category"],
                "cache_hit": True,
                "trace_id": current_trace_id
            }
        )
    
    if intent_data["category"] == "financial_policy":
        system_context = "You are a universal AI assistant. The user is asking about billing, refunds, or policy. Be highly precise, professional, and do not make up financial rules."
    elif intent_data["category"] == "technical_support":
        system_context = "You are a universal AI technical support assistant. Provide clear, step-by-step troubleshooting advice."
    else:
        system_context = "You are a universal, helpful AI assistant. Answer general questions politely."

    try:
        # --- 3. APPLYING THE LOCK ---
        async with gpu_semaphore:
            chat_completion = await groq_client.chat.completions.create(
                messages=[
                    {"role": "system", "content": system_context},
                    {"role": "user", "content": safe_prompt}
                ],
                model=settings.GROQ_MODEL,
                temperature=0.7 if intent_data["risk_level"] == "LOW" else 0.3
            )
            ai_response_text = chat_completion.choices[0].message.content
        
        # --- STAGE 3: STORE MEMORY FOR NEXT TIME (Updated with confidence score) ---
        vector_cache.store_in_cache(
            prompt=safe_prompt,
            embedding=prompt_embedding,
            response=ai_response_text,
            category=intent_data["category"],
            confidence=intent_data["confidence"]
        )
        
        return ChatResponse(
            response=ai_response_text,
            metadata={
                "source": "groq_cloud",
                "intent_category": intent_data["category"],
                "cache_hit": False,
                "trace_id": current_trace_id
            }
        )
        
    except Exception as e:
        return ChatResponse(
            response="I am currently experiencing connection difficulties. Please try again shortly.",
            metadata={"source": "fallback", "status": "error", "trace_id": current_trace_id}
        )