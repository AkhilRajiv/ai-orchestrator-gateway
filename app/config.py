from pydantic_settings import BaseSettings, SettingsConfigDict

class Settings(BaseSettings):
    # Base Application Metadata
    PROJECT_NAME: str = "AI Response Orchestrator"
    VERSION: str = "4.1.0"
    API_V1_STR: str = "/api/v1"

    # Stage 1: Defense & Routing Config
    REDIS_URL: str = "redis://localhost:6379/0"
    RATE_LIMIT_PER_MINUTE: int = 50

    # Stage 4: Concurrency Thresholds
    SEMAPHORE_LIMIT: int = 2
    QUEUE_OVERFLOW_LIMIT: int = 5

    # Pydantic v2 syntax for environment variables
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8")

# Create a global instance to be imported across the app
settings = Settings()