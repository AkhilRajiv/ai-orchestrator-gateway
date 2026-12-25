"""Provider-independent LLM contracts, pricing helpers, and deterministic mock (Phase 3.1)."""

from app.providers.base import (
    BREAKER_TRIP_ERROR_CODES,
    FALLBACK_ELIGIBLE_ERROR_CODES,
    RETRYABLE_ERROR_CODES,
    ChatMessage,
    InferenceRequest,
    InferenceResponse,
    LLMProvider,
    MessageRole,
    ModelDescriptor,
    PrivacyTier,
    ProviderCapabilities,
    ProviderError,
    ProviderErrorCode,
    ProviderHealth,
    ResponseFormatSpec,
    StreamChunk,
    UsageMetrics,
    is_pii_allowed_for_provider,
    redact_secrets,
)
from app.providers.factory import (
    build_default_registry,
    get_zdr_approved_providers,
    parse_csv_list,
    populate_default_registry,
)
from app.providers.local_engine import LocalEngineProvider
from app.providers.mock import MockProvider
from app.providers.openai_compat import OpenAICompatibleAdapter
from app.providers.policy import (
    PolicyDecision,
    PolicyRequest,
    RejectionReason,
    can_fallback_after_error,
    select_provider_candidates,
)
from app.providers.pricing import ModelPricing, PricingTable, estimate_cost_usd
from app.providers.registry import ProviderRegistry
from app.providers.security import (
    DEFAULT_ALLOWED_SECRET_ENV_REFS,
    resolve_secret_from_env,
    validate_extra_headers,
    validate_provider_base_url,
    validate_secret_env_ref,
)

__all__ = [
    "BREAKER_TRIP_ERROR_CODES",
    "DEFAULT_ALLOWED_SECRET_ENV_REFS",
    "FALLBACK_ELIGIBLE_ERROR_CODES",
    "RETRYABLE_ERROR_CODES",
    "ChatMessage",
    "InferenceRequest",
    "InferenceResponse",
    "LLMProvider",
    "LocalEngineProvider",
    "MessageRole",
    "MockProvider",
    "ModelDescriptor",
    "ModelPricing",
    "OpenAICompatibleAdapter",
    "PolicyDecision",
    "PolicyRequest",
    "PricingTable",
    "PrivacyTier",
    "ProviderCapabilities",
    "ProviderError",
    "ProviderErrorCode",
    "ProviderHealth",
    "ProviderRegistry",
    "RejectionReason",
    "ResponseFormatSpec",
    "StreamChunk",
    "UsageMetrics",
    "build_default_registry",
    "can_fallback_after_error",
    "estimate_cost_usd",
    "get_zdr_approved_providers",
    "is_pii_allowed_for_provider",
    "parse_csv_list",
    "populate_default_registry",
    "redact_secrets",
    "resolve_secret_from_env",
    "select_provider_candidates",
    "validate_extra_headers",
    "validate_provider_base_url",
    "validate_secret_env_ref",
]
