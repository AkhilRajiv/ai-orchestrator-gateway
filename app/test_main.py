from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import asyncio

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173"], 
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
# pre
class ChatRequest(BaseModel):
    prompt: str
    session_id: str = "demo-session-123"

@app.post("/api/v1/chat")
async def chat_endpoint(request: ChatRequest):
    # Simulate a 1.5 second processing delay for the UI loading animation
    await asyncio.sleep(1.5)
    
    return {
        "response": f"Processed via RTX 4050: I received your prompt -> '{request.prompt}'. The orchestration pipeline executed successfully.",
        "status": "success",
        "metadata": {
            "source": "Local RTX4050",
            "intent_category": "technical_support",
            "confidence": 0.92,
            "cache_hit": False,
            "trace_id": "req_938v2a"
        }
    }