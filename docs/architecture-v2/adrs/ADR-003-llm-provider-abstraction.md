# ADR-003: LLM Provider Abstraction & Registry

- **Status:** Approved (2026-12-23)
- **Scope:** Inference orchestration layer

## Context & Problem

Today `app/router.py` imports `AsyncGroq` directly, reads `settings.GROQ_API_KEY` (required in `app/config.py`), hardcodes `circuit_breaker:groq:*`, hardcodes Groq `confidence_score = 0.95`, and discards token usage metadata. Switching or adding cloud/local providers requires modifying core routing code.

## Options Considered

1. **Maintain separate vendor-specific adapters in `router.py`**
2. **Adopt `litellm` as a meta-SDK dependency**
3. **Thin internal `LLMProvider` protocol + `OpenAICompatibleAdapter` + `ProviderRegistry` + `MockProvider`**

## Decision

Adopt **Option 3** (no mandatory `litellm` dependency for now):
- Define an internal async `LLMProvider` protocol (`generate`, `stream`, `health_check`, `list_models`, `get_capabilities`, `normalize_usage`, `close`).
- Implement **`OpenAICompatibleAdapter`** built on `httpx.AsyncClient` with explicit per-provider capability flags and quirk handlers (covering Groq, Gemini's OpenAI endpoint, OpenRouter, Cerebras, DeepSeek, Ollama, vLLM, and the optional local Qwen HTTP worker).
- Implement **`ProviderRegistry`** loaded from deployment configuration (`provider_configs`), exposing discovered models/capabilities and per-provider Redis circuit breakers (`cb:{provider_id}:*`).
- Implement **`MockProvider`** for deterministic CI/unit/E2E testing without external network calls or credits.
- No permanent primary/fallback provider is selected in Phase 0B; candidates are benchmarked identically in Phase 3.

## Rationale

LiteLLM adds a large fast-moving transitive dependency tree and abstracts away subtle error/privacy/streaming details we explicitly need to control (zero-retention routing, cancellation, exact token metering, normalized error taxonomy). A thin internal adapter covers all shortlisted OpenAI-compatible vendors cleanly with full observability and zero lock-in.

## Consequences & Trade-offs

- **Positive:** Zero vendor lock-in, tiny core dependency footprint, deterministic CI via `MockProvider`, explicit quirk handling per provider.
- **Negative:** Slight upfront code to maintain SSE parsing and provider quirk flags (documented in `PROVIDER_AND_EMBEDDING_SPEC.md`).

## Reconsideration Conditions

Revisit adopting `litellm` or native SDK adapters if V2 later requires 10+ non-OpenAI-compatible APIs (e.g., proprietary batch APIs, Bedrock SigV4, Vertex IAM, or native multimodal protocols).
