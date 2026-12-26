from pydantic import model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

class Settings(BaseSettings):
    # Base Application Metadata & Environment
    PROJECT_NAME: str = "AI Response Orchestrator"
    VERSION: str = "4.1.0"
    API_V1_STR: str = "/api/v1"
    APP_ENV: str = "development"  # development | test | staging | production

    # Legacy compatibility gate (MUST be false in staging/production)
    ALLOW_LEGACY_UNAUTH_CHAT: bool = True

    # Stage 1: Defense & Routing Config
    REDIS_URL: str = "redis://localhost:6379/0"
    RATE_LIMIT_PER_MINUTE: int = 50
    TENANT_RATE_LIMIT_PER_MINUTE: int = 60
    TENANT_TOKEN_LIMIT_PER_MINUTE: int = 60_000
    RATE_LIMIT_FAIL_CLOSED: bool = False  # Forced True in staging/production
    TRUSTED_PROXY_IPS: str = ""  # Comma-separated IPs/CIDRs; empty = trust no forwarded headers
    ENABLE_API_DOCS: bool | None = None  # None = enabled in dev/test, disabled in staging/production

    # Stage 4 & 7: Fallback & Cloud AI Config (optional — gateway boots with zero provider keys)
    GROQ_API_KEY: str = ""
    GROQ_MODEL: str = "llama-3.1-8b-instant"  # Override in .env if account uses a newer model
    GROQ_BASE_URL: str = "https://api.groq.com/openai/v1"
    GROQ_TIMEOUT_SECONDS: float = 15.0

    # Phase 3.4: Provider-independent orchestration configuration (CPU-first defaults)
    DEFAULT_PROVIDER_ORDER: str = ""  # Comma-separated provider IDs; empty = deterministic registered order
    DEFAULT_PROVIDER_MODEL: str = ""  # Optional override; defaults per provider when blank
    ZDR_APPROVED_PROVIDERS: str = ""  # Comma-separated provider IDs explicitly approved for PII when zdr_verified
    ALLOW_HTTP_LOCAL_PROVIDERS: bool = False
    ALLOWED_PRIVATE_PROVIDER_HOSTS: str = ""  # Comma-separated host:port allowlist entries
    PROVIDER_MAX_RETRIES: int = 0
    PROVIDER_DEFAULT_MAX_TOKENS: int = 512
    PROVIDER_DNS_EGRESS_CHECK: bool = True  # Pre-connect DNS IP check in staging/production (defense-in-depth)

    # Optional Admin API Key (when set, protects /api/v1/dlq endpoints via X-API-Key header)
    ADMIN_API_KEY: str = ""
    DLQ_REQUIRE_AUTH: bool = False  # Forced True in staging/production

    # Metrics protection (fail-closed in staging/production unless METRICS_ALLOW_UNAUTH_INTERNAL=true)
    METRICS_REQUIRE_AUTH: bool = False
    METRICS_AUTH_TOKEN: str = ""
    METRICS_ALLOW_UNAUTH_INTERNAL: bool = False

    # Optional Embedding & Local Inference Modes (CPU-only safe defaults; zero downloads on import)
    EMBEDDING_MODE: str = "disabled"  # disabled | local_minilm | openai_compatible
    EMBEDDING_MODEL: str = "all-MiniLM-L6-v2"
    EMBEDDING_DIMENSION: int = 384
    LOCAL_INFERENCE_ENABLED: bool = False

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

    # Stage 3: Vector Cache Config (versioned collections never touch legacy orchestrator_cache)
    QDRANT_URL: str = "http://localhost:6333"
    QDRANT_CACHE_PREFIX: str = "aog_cache"
    QDRANT_CACHE_SCHEMA_VERSION: int = 1
    QDRANT_LEGACY_COLLECTION: str = "orchestrator_cache"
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

    # Optional PostgreSQL Audit / V2 Authoritative Persistence
    POSTGRES_ENABLED: bool = False
    DATABASE_URL: str = ""
    DATABASE_POOL_SIZE: int = 5
    DATABASE_MAX_OVERFLOW: int = 10
    DATABASE_POOL_TIMEOUT: int = 30
    DATABASE_ECHO: bool = False

    # Data Retention Defaults (days; 0 = unlimited in development)
    AUDIT_RETENTION_DAYS: int = 90
    DLQ_RETENTION_DAYS: int = 90
    USAGE_RETENTION_DAYS: int = 365

    # Phase 2 Auth, Session, Invite & CSRF Settings
    SESSION_COOKIE_NAME: str = "aog_session"
    SESSION_COOKIE_SECURE: bool = False  # Forced True in staging/production
    SESSION_COOKIE_SAMESITE: str = "lax"
    SESSION_IDLE_TTL_HOURS: int = 24 * 14
    INVITE_TTL_HOURS: int = 24 * 7
    CSRF_HEADER_NAME: str = "X-CSRF-Token"
    CSRF_SECRET_KEY: str = ""  # Required (>=32 chars) in staging/production
    OBSERVABILITY_REQUIRE_AUTH: bool = False  # Forced True in staging/production
    LOGIN_RATE_LIMIT_PER_MINUTE: int = 10
    AUTH_RATE_LIMIT_FAIL_CLOSED: bool = False  # Forced True in staging/production
    API_KEY_LAST_USED_DEBOUNCE_SECONDS: int = 60

    # CORS Config
    CORS_ALLOWED_ORIGINS: str = "http://localhost:5173"

    # Local Storage Defaults (D: drive lock when env vars are unset)
    HF_HOME_DEFAULT: str = r"D:\projects\ai-orchestrator\hf_cache"
    TORCH_HOME_DEFAULT: str = r"D:\projects\ai-orchestrator\hf_cache\torch"

    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    @model_validator(mode="after")
    def _validate_bounds(self) -> "Settings":
        env = self.APP_ENV.strip().lower()
        if env not in ("development", "test", "staging", "production"):
            raise ValueError("APP_ENV must be one of: development, test, staging, production")
        self.APP_ENV = env

        emb_mode = self.EMBEDDING_MODE.strip().lower()
        if emb_mode not in ("disabled", "local_minilm", "openai_compatible"):
            raise ValueError("EMBEDDING_MODE must be one of: disabled, local_minilm, openai_compatible")
        self.EMBEDDING_MODE = emb_mode

        if self.METRICS_REQUIRE_AUTH and not self.METRICS_AUTH_TOKEN.strip():
            raise ValueError("METRICS_AUTH_TOKEN must be set when METRICS_REQUIRE_AUTH=true")

        if self.APP_ENV in ("staging", "production"):
            if self.ALLOW_LEGACY_UNAUTH_CHAT:
                raise ValueError(
                    "ALLOW_LEGACY_UNAUTH_CHAT must be false in staging/production (fail-closed)."
                )
            origins = [o.strip() for o in self.CORS_ALLOWED_ORIGINS.split(",") if o.strip()]
            if not origins or "*" in origins:
                raise ValueError(
                    "CORS_ALLOWED_ORIGINS cannot be empty or contain '*' in staging/production."
                )
            if not self.SESSION_COOKIE_SECURE:
                raise ValueError(
                    "SESSION_COOKIE_SECURE must be true in staging/production."
                )
            if not self.DATABASE_URL.strip():
                raise ValueError(
                    "DATABASE_URL must be configured in staging/production."
                )
            if len(self.CSRF_SECRET_KEY.strip()) < 32:
                raise ValueError(
                    "CSRF_SECRET_KEY must be at least 32 characters in staging/production."
                )

        if self.RATE_LIMIT_PER_MINUTE < 1:
            raise ValueError("RATE_LIMIT_PER_MINUTE must be >= 1")
        if self.TENANT_RATE_LIMIT_PER_MINUTE < 1:
            raise ValueError("TENANT_RATE_LIMIT_PER_MINUTE must be >= 1")
        if self.TENANT_TOKEN_LIMIT_PER_MINUTE < 1:
            raise ValueError("TENANT_TOKEN_LIMIT_PER_MINUTE must be >= 1")
        if self.SEMAPHORE_LIMIT < 1:
            raise ValueError("SEMAPHORE_LIMIT must be >= 1")
        if self.LOCAL_MAX_NEW_TOKENS < 16:
            raise ValueError("LOCAL_MAX_NEW_TOKENS must be >= 16")
        if not (0.0 <= self.LOCAL_TEMPERATURE <= 2.0):
            raise ValueError("LOCAL_TEMPERATURE must be between 0.0 and 2.0")
        if self.GROQ_TIMEOUT_SECONDS <= 0:
            raise ValueError("GROQ_TIMEOUT_SECONDS must be > 0")
        if self.PROVIDER_MAX_RETRIES < 0 or self.PROVIDER_MAX_RETRIES > 5:
            raise ValueError("PROVIDER_MAX_RETRIES must be between 0 and 5")
        if self.PROVIDER_DEFAULT_MAX_TOKENS < 16 or self.PROVIDER_DEFAULT_MAX_TOKENS > 65_536:
            raise ValueError("PROVIDER_DEFAULT_MAX_TOKENS must be between 16 and 65536")
        if not (0.0 <= self.NEAR_MISS_THRESHOLD <= self.CACHE_SIMILARITY_THRESHOLD <= 1.0):
            raise ValueError("Require 0.0 <= NEAR_MISS_THRESHOLD <= CACHE_SIMILARITY_THRESHOLD <= 1.0")
        if self.EMBEDDING_DIMENSION < 1:
            raise ValueError("EMBEDDING_DIMENSION must be >= 1")
        if self.QDRANT_CACHE_SCHEMA_VERSION < 1:
            raise ValueError("QDRANT_CACHE_SCHEMA_VERSION must be >= 1")
        if not (0.0 <= self.INTENT_DRIFT_HIGH_THRESHOLD <= self.INTENT_DRIFT_MODERATE_THRESHOLD <= 1.0):
            raise ValueError("Require 0.0 <= INTENT_DRIFT_HIGH_THRESHOLD <= INTENT_DRIFT_MODERATE_THRESHOLD <= 1.0")
        if not (0.0 <= self.ROUTER_CLOUD_CONFIDENCE_THRESHOLD <= 1.0):
            raise ValueError("ROUTER_CLOUD_CONFIDENCE_THRESHOLD must be between 0.0 and 1.0")
        if self.SESSION_HISTORY_MAX_CHARS < 64:
            raise ValueError("SESSION_HISTORY_MAX_CHARS must be >= 64")
        if self.DATABASE_POOL_SIZE < 1:
            raise ValueError("DATABASE_POOL_SIZE must be >= 1")
        if self.DATABASE_MAX_OVERFLOW < 0:
            raise ValueError("DATABASE_MAX_OVERFLOW must be >= 0")
        if self.DATABASE_POOL_TIMEOUT < 1:
            raise ValueError("DATABASE_POOL_TIMEOUT must be >= 1")
        if self.AUDIT_RETENTION_DAYS < 0 or self.DLQ_RETENTION_DAYS < 0 or self.USAGE_RETENTION_DAYS < 0:
            raise ValueError("Retention days must be >= 0 (0 = unlimited)")
        if self.SESSION_COOKIE_SAMESITE.strip().lower() not in ("lax", "strict", "none"):
            raise ValueError("SESSION_COOKIE_SAMESITE must be one of: lax, strict, none")
        self.SESSION_COOKIE_SAMESITE = self.SESSION_COOKIE_SAMESITE.strip().lower()
        if self.SESSION_IDLE_TTL_HOURS < 1 or self.INVITE_TTL_HOURS < 1:
            raise ValueError("SESSION_IDLE_TTL_HOURS and INVITE_TTL_HOURS must be >= 1")
        if self.LOGIN_RATE_LIMIT_PER_MINUTE < 1:
            raise ValueError("LOGIN_RATE_LIMIT_PER_MINUTE must be >= 1")
        return self

    def api_docs_enabled(self) -> bool:
        """Returns whether OpenAPI/Swagger/ReDoc endpoints should be exposed."""
        if self.ENABLE_API_DOCS is not None:
            return bool(self.ENABLE_API_DOCS)
        return self.APP_ENV not in ("staging", "production")

settings = Settings()