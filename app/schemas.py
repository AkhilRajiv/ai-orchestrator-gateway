import json
from pydantic import BaseModel, Field, ValidationError

class ChatRequest(BaseModel):
    # Stage 1 OOM defense: hard limit of 1000 characters
    prompt: str = Field(
        ...,
        min_length=1,
        max_length=1000,
        description="The text prompt from the user.",
    )
    # Strict session_id validation prevents Redis key injection and unbounded key names
    session_id: str = Field(
        default="anonymous",
        min_length=1,
        max_length=64,
        pattern=r"^[A-Za-z0-9_-]+$",
        description="Tracking ID for the current user/session.",
    )

class ChatResponse(BaseModel):
    response: str
    # Stage 8 Metadata Watermark
    metadata: dict = Field(
        default_factory=dict, 
        description="System routing, confidence, and observability metadata."
    )

class AIStructuredOutput(BaseModel):
    answer: str = Field(..., description="The direct, concise answer to the user's prompt without conversational filler.")
    intent_category: str = Field(..., description="The classification of the user's query (e.g., 'technical', 'financial', 'general').")
    confidence_score: float = Field(..., ge=0.0, le=1.0, description="The AI's confidence in its own answer, from 0.0 to 1.0.")
    requires_action: bool = Field(default=False, description="True if the user is asking the system to DO something, False if just asking a question.")