from pydantic import BaseModel, Field

class ChatRequest(BaseModel):
    # This is your Stage 1 OOM Defense. Hard limit of 1000 characters.
    prompt: str = Field(
        ..., 
        min_length=1, 
        max_length=1000, 
        description="The text prompt from the user."
    )
    # Optional tracking for Stage 8 observability
    session_id: str = Field(
        default="anonymous", 
        description="Tracking ID for the current user/session."
    )

class ChatResponse(BaseModel):
    response: str
    # Stage 8 Metadata Watermark
    metadata: dict = Field(
        default_factory=dict, 
        description="System routing, confidence, and observability metadata."
    )