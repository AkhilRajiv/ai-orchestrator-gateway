import time
from uuid import uuid4
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
import redis.asyncio as redis
from app.config import settings
from app.schemas import ChatRequest, ChatResponse

# Initialize the FastAPI Application
app = FastAPI(
    title=settings.PROJECT_NAME,
    version=settings.VERSION,
    description="AI Response Orchestrator Gateway"
)

# Initialize Async Redis Client
redis_client = redis.from_url(settings.REDIS_URL, decode_responses=True)

# --- STAGE 1: Defense Middleware (Tracing & Rate Limiting) ---

@app.middleware("http")
async def gateway_defense_middleware(request: Request, call_next):
    """
    Intercepts every incoming request to:
    1. Enforce strict Redis rate limiting.
    2. Generate a Trace ID.
    3. Measure latency.
    """
    # -- 1. RATE LIMITING (O(1) Redis Check) --
    client_ip = request.client.host
    redis_key = f"rate_limit:{client_ip}"
    
    try:
        # Increment request count
        request_count = await redis_client.incr(redis_key)
        
        # If this is the first request in the window, set the expiry timer to 60 seconds
        if request_count == 1:
            await redis_client.expire(redis_key, 60)
            
        # Check if they exceeded the limit
        if request_count > settings.RATE_LIMIT_PER_MINUTE:
            return JSONResponse(
                status_code=429, 
                content={"detail": "Too Many Requests. Rate limit exceeded."}
            )
    except Exception as e:
        # If Redis goes down, we fail open (allow the request) to prevent a total outage
        print(f"Redis connection warning: {e}")

    # -- 2. TRACE INITIALIZATION --
    trace_id = str(uuid4())
    request.state.trace_id = trace_id
    start_time = time.perf_counter()
    
    # Process the actual request
    response = await call_next(request)
    
    # -- 3. OBSERVABILITY INJECTION --
    process_time = time.perf_counter() - start_time
    response.headers["X-Trace-Id"] = trace_id
    response.headers["X-Process-Time-Sec"] = str(round(process_time, 4))
    
    return response

# --- STAGE 1: Health & Readiness Endpoints ---

@app.get("/health")
async def health_check():
    """Verifies process liveness."""
    return {"status": "alive", "version": settings.VERSION}

@app.get("/ready")
async def readiness_check():
    """Verifies downstream dependencies."""
    try:
        await redis_client.ping()
        redis_status = "connected"
    except:
        redis_status = "disconnected"
        
    return {"status": "ready", "redis": redis_status}

# --- STAGE 1: Ingestion Gateway ---

@app.post(f"{settings.API_V1_STR}/chat", response_model=ChatResponse)
async def chat_endpoint(request: ChatRequest, fast_req: Request):
    """Main entry point for user requests."""
    current_trace_id = getattr(fast_req.state, "trace_id", "unknown")
    
    return ChatResponse(
        response=f"Gateway successfully received your prompt: '{request.prompt}'",
        metadata={
            "source": "gateway_mock", 
            "status": "processing",
            "trace_id": current_trace_id
        }
    )