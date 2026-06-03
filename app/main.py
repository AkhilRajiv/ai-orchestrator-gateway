import time
from uuid import uuid4
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
import redis.asyncio as redis
from groq import AsyncGroq  # Import the asynchronous Groq client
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

# Initialize Async Groq Client (Automatically picks up settings.GROQ_API_KEY)
groq_client = AsyncGroq(api_key=settings.GROQ_API_KEY)

# --- STAGE 1: Defense Middleware (Tracing & Rate Limiting) ---

@app.middleware("http")
async def gateway_defense_middleware(request: Request, call_next):
    client_ip = request.client.host
    redis_key = f"rate_limit:{client_ip}"
    
    try:
        request_count = await redis_client.incr(redis_key)
        if request_count == 1:
            await redis_client.expire(redis_key, 60)
            
        if request_count > settings.RATE_LIMIT_PER_MINUTE:
            return JSONResponse(
                status_code=429, 
                content={"detail": "Too Many Requests. Rate limit exceeded."}
            )
    except Exception as e:
        print(f"Redis connection warning: {e}")

    trace_id = str(uuid4())
    request.state.trace_id = trace_id
    start_time = time.perf_counter()
    
    response = await call_next(request)
    
    process_time = time.perf_counter() - start_time
    response.headers["X-Trace-Id"] = trace_id
    response.headers["X-Process-Time-Sec"] = str(round(process_time, 4))
    
    return response

# --- STAGE 1: Health & Readiness Endpoints ---

@app.get("/health")
async def health_check():
    return {"status": "alive", "version": settings.VERSION}

@app.get("/ready")
async def readiness_check():
    try:
        await redis_client.ping()
        redis_status = "connected"
    except:
        redis_status = "disconnected"
        
    return {"status": "ready", "redis": redis_status}

# --- STAGE 4 & 7: Live Cloud AI Generation Endpoint ---

@app.post(f"{settings.API_V1_STR}/chat", response_model=ChatResponse)
async def chat_endpoint(request: ChatRequest, fast_req: Request):
    """
    Main entry point for user requests.
    Routes directly to Groq Cloud (Llama 3) asynchronously.
    """
    current_trace_id = getattr(fast_req.state, "trace_id", "unknown")
    
    try:
        # Call the Groq API asynchronously using the model configured in config.py
        chat_completion = await groq_client.chat.completions.create(
            messages=[
                {
                    "role": "system",
                    "content": "You are a helpful customer service assistant for Swiggy."
                },
                {
                    "role": "user",
                    "content": request.prompt
                }
            ],
            model=settings.GROQ_MODEL,
            temperature=0.7
        )
        
        # Extract the raw text response from the model
        ai_response_text = chat_completion.choices[0].message.content
        
        return ChatResponse(
            response=ai_response_text,
            metadata={
                "source": "groq_cloud_fallback", 
                "model_used": settings.GROQ_MODEL,
                "status": "success",
                "trace_id": current_trace_id
            }
        )
        
    except Exception as e:
        # Stage 7 Graceful Degradation: If the API fails or times out, return a safe string
        return ChatResponse(
            response="I am currently experiencing connection difficulties. Please try again shortly.",
            metadata={
                "source": "graceful_degradation_fallback",
                "status": "error",
                "error_details": str(e),
                "trace_id": current_trace_id
            }
        )