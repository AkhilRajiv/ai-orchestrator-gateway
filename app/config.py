from pydantic import model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

class Settings(BaseSettings):
    # Base Application Metadata
    PROJECT_NAME: str = "AI Response Orchestrator"
    VERSION: str = "4.1.0"
    API_V1_STR: str = "/api/v1"

    # Stage 1: Defense & Routing Config
    REDIS_URL: str = "redis://localhost:6379/0"
    RATE_LIMIT_PER_MINUTE: int = 50

    # Stage 4 & 7: Fallback & Cloud AI Config
    GROQ_API_KEY: str
    GROQ_MODEL: str = "llama-3.1-8b-instant"  # Override in .env if account uses a newer model
    GROQ_TIMEOUT_SECONDS: float = 15.0

    # Optional Admin API Key (when set, protects /api/v1/dlq endpoints via X-API-Key header)
    ADMIN_API_KEY: str = ""

    # Stage 4: Concurrency & Local Inference Tuning (RTX 4050 6GB VRAM)
    # Single-flight local execution prevents unsafe concurrent generation & VRAM spikes
    SEMAPHORE_LIMIT: int = 1
    QUEUE_OVERFLOW_LIMIT: int = 5
    LOCAL_MAX_NEW_TOKENS: int = 384
    LOCAL_TEMPERATURE: float = 0.2

    # Intent Classification & Routing Thresholds (calibrated against multi-prototype MiniLM eval)
    ROUTER_CLOUD_CONFIDENCE_THRESHOLD: float = 0.35
    INTENT_DRIFT_HIGH_THRESHOLD: float = 0.28
    INTENT_DRIFT_MODERATE_THRESHOLD: float = 0.40

    # Stage 3: Vector Cache Config
    QDRANT_URL: str = "http://localhost:6333"
    CACHE_SIMILARITY_THRESHOLD: float = 0.90
    NEAR_MISS_THRESHOLD: float = 0.75

    # Stage 11: Session Memory Config (number of messages = 2 * turns)
    SESSION_HISTORY_READ_MESSAGES: int = 6
    SESSION_HISTORY_MAX_MESSAGES: int = 10
    SESSION_HISTORY_MAX_CHARS: int = 1800
    SESSION_TTL_SECONDS: int = 3600

    # Dead Letter Queue Config
    DLQ_REDIS_KEY: str = "dead_letter_queue"
    DLQ_MAX_RETRIES: int = 3
    DLQ_RETRY_LOCK_TTL_SECONDS: int = 60

    # Observability / Prometheus Config
    PROMETHEUS_URL: str = "http://localhost:9090"
    RECENT_TRACES_MAX_SIZE: int = 50

    # OpenTelemetry Tracing Config (SDK active; exporter opt-in so offline runs never fail)
    OTEL_ENABLED: bool = True
    OTEL_SERVICE_NAME: str = "ai-orchestrator-gateway"
    OTEL_EXPORTER: str = "none"  # none | console | otlp
    OTEL_EXPORTER_OTLP_ENDPOINT: str = ""

    # Optional PostgreSQL Audit Persistence (disabled by default; no raw PII ever stored)
    POSTGRES_ENABLED: bool = False
    DATABASE_URL: str = ""

    # CORS Config
    CORS_ALLOWED_ORIGINS: str = "http://localhost:5173"

    # Local Storage Defaults (D: drive lock when env vars are unset)
    HF_HOME_DEFAULT: str = r"D:\projects\ai-orchestrator\hf_cache"
    TORCH_HOME_DEFAULT: str = r"D:\projects\ai-orchestrator\hf_cache\torch"

    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    @model_validator(mode="after")
    def _validate_bounds(self) -> "Settings":
        if self.RATE_LIMIT_PER_MINUTE < 1:
            raise ValueError("RATE_LIMIT_PER_MINUTE must be >= 1")
        if self.SEMAPHORE_LIMIT < 1:
            raise ValueError("SEMAPHORE_LIMIT must be >= 1")
        if self.LOCAL_MAX_NEW_TOKENS < 16:
            raise ValueError("LOCAL_MAX_NEW_TOKENS must be >= 16")
        if not (0.0 <= self.LOCAL_TEMPERATURE <= 2.0):
            raise ValueError("LOCAL_TEMPERATURE must be between 0.0 and 2.0")
        if self.GROQ_TIMEOUT_SECONDS <= 0:
            raise ValueError("GROQ_TIMEOUT_SECONDS must be > 0")
        if not (0.0 <= self.NEAR_MISS_THRESHOLD <= self.CACHE_SIMILARITY_THRESHOLD <= 1.0):
            raise ValueError("Require 0.0 <= NEAR_MISS_THRESHOLD <= CACHE_SIMILARITY_THRESHOLD <= 1.0")
        if not (0.0 <= self.INTENT_DRIFT_HIGH_THRESHOLD <= self.INTENT_DRIFT_MODERATE_THRESHOLD <= 1.0):
            raise ValueError("Require 0.0 <= INTENT_DRIFT_HIGH_THRESHOLD <= INTENT_DRIFT_MODERATE_THRESHOLD <= 1.0")
        if not (0.0 <= self.ROUTER_CLOUD_CONFIDENCE_THRESHOLD <= 1.0):
            raise ValueError("ROUTER_CLOUD_CONFIDENCE_THRESHOLD must be between 0.0 and 1.0")
        if self.SESSION_HISTORY_MAX_CHARS < 64:
            raise ValueError("SESSION_HISTORY_MAX_CHARS must be >= 64")
        return self

settings = Settings()