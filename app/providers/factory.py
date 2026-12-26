"""Lazy provider registry factory (Phase 3.4).

Constructs configured adapters strictly at application startup (NOT module import).
Never reads ``.env`` files directly, never logs secrets, and never makes live API calls.
"""

from __future__ import annotations

from typing import Any

from app.config import settings
from app.providers.base import ProviderCapabilities
from app.providers.local_engine import LocalEngineProvider
from app.providers.openai_compat import OpenAICompatibleAdapter
from app.providers.pricing import PricingTable
from app.providers.registry import ProviderRegistry
from app.providers.security import resolve_secret_from_env, validate_provider_base_url


def parse_csv_list(raw: str | None) -> tuple[str, ...]:
    """Splits a comma-separated config string into a normalized tuple of non-empty items."""
    if not raw:
        return ()
    seen: set[str] = set()
    items: list[str] = []
    for part in str(raw).split(","):
        cleaned = part.strip()
        if cleaned and cleaned not in seen:
            seen.add(cleaned)
            items.append(cleaned)
    return tuple(items)


def get_zdr_approved_providers(raw: str | None = None) -> frozenset[str]:
    """Returns lowercase provider IDs explicitly approved by platform policy for PII."""
    source = settings.ZDR_APPROVED_PROVIDERS if raw is None else raw
    return frozenset(item.lower() for item in parse_csv_list(source))


def populate_default_registry(
    registry: ProviderRegistry,
    *,
    local_llm: Any = None,
    pricing_table: PricingTable | None = None,
) -> list[str]:
    """Lazily registers configured providers into ``registry``. Returns newly registered IDs.

    - Resolves API keys strictly through ``validate_secret_env_ref`` / ``resolve_secret_from_env``.
    - Validates base URLs through ``validate_provider_base_url`` before constructing adapters.
    - Assigns ``privacy_tier="standard_no_train"`` to cloud adapters by default (never assumes ZDR).
    - Makes zero network calls and never logs secret values.
    """
    registered: list[str] = []
    table = pricing_table if pricing_table is not None else PricingTable()
    allowed_private = parse_csv_list(settings.ALLOWED_PRIVATE_PROVIDER_HOSTS)

    # 1. Optional Groq via OpenAI-compatible HTTP adapter (zero AsyncGroq SDK dependency)
    if "groq" not in registry:
        groq_key = resolve_secret_from_env("GROQ_API_KEY")
        if groq_key:
            base_url = validate_provider_base_url(
                settings.GROQ_BASE_URL,
                app_env=settings.APP_ENV,
                allow_http_local=settings.ALLOW_HTTP_LOCAL_PROVIDERS,
                allowed_private_hosts=allowed_private,
            )
            groq_model = settings.GROQ_MODEL.strip()
            groq_caps = ProviderCapabilities(
                supports_streaming=True,
                supports_json_object=True,
                supports_json_schema=False,
                supports_tool_calling=True,
                supports_tools_with_json_schema=False,
                supports_usage_in_stream=True,
                supports_reasoning_effort=False,
                supports_system_role=True,
                max_context_tokens=8192,
                max_output_tokens=4096,
                privacy_tier="standard_no_train",
            )
            adapter = OpenAICompatibleAdapter(
                provider_id="groq",
                base_url=base_url,
                api_key=groq_key,
                models={groq_model: groq_caps},
                pricing_table=table,
                app_env=settings.APP_ENV,
                allow_http_local=settings.ALLOW_HTTP_LOCAL_PROVIDERS,
                allowed_private_hosts=allowed_private,
                read_timeout=float(settings.GROQ_TIMEOUT_SECONDS),
                max_retries=int(settings.PROVIDER_MAX_RETRIES),
                enforce_dns_egress_check=bool(
                    settings.PROVIDER_DNS_EGRESS_CHECK
                    and settings.APP_ENV in ("staging", "production")
                ),
            )
            registry.register(adapter)
            registered.append("groq")

    # 2. Optional in-process local engine (registered only when already loaded)
    if local_llm is not None and "local_qwen" not in registry:
        registry.register(LocalEngineProvider(local_llm, provider_id="local_qwen"))
        registered.append("local_qwen")

    return registered


def build_default_registry(
    *,
    local_llm: Any = None,
    pricing_table: PricingTable | None = None,
) -> ProviderRegistry:
    """Creates and populates a fresh ``ProviderRegistry`` without making live network calls."""
    registry = ProviderRegistry()
    populate_default_registry(registry, local_llm=local_llm, pricing_table=pricing_table)
    return registry
