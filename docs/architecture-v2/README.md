# Universal AI Response Orchestrator Gateway — Architecture V2 Specifications

**Status:** Phase 0B — Approved Design & Specification Baseline (awaiting final sign-off before Phase 1)  
**Target Scale (V2.0):** Portfolio/demo + invited group (5–50 users; **no public open registration**)  
**Primary Deployment Progression:** Windows + WSL2/Docker Desktop (`D:` drive dev) → Clean Ubuntu Linux (pinned Docker Compose)  
**Last Updated:** 2026-12-23

> [!IMPORTANT]
> This directory is a **documentation-only specification baseline**. No application code, Docker files, `.env`, or runtime services have been modified for Architecture V2 yet. Existing Phase 1–6 implementation remains intact on `main`.

---

## Document Index

| Document | Purpose |
| :--- | :--- |
| [REGRESSION_CHECKLIST.md](./REGRESSION_CHECKLIST.md) | Legacy Phase 1–6 compatibility protection checklist & intentional changes log |
| [DATABASE_SCHEMA.md](./DATABASE_SCHEMA.md) | PostgreSQL ER diagram, tables, constraints, indexes, 90-day retention, cascade deletion, and Alembic migration plan |
| [TENANT_ISOLATION_AND_SECURITY.md](./TENANT_ISOLATION_AND_SECURITY.md) | `TenantContext`, fail-closed auth, RBAC/scopes, cross-store isolation (Postgres/Redis/Qdrant/Celery/DLQ), privacy modes & routing policies |
| [PROVIDER_AND_EMBEDDING_SPEC.md](./PROVIDER_AND_EMBEDDING_SPEC.md) | `LLMProvider` & `EmbeddingProvider` contracts, OpenAI-compatibility differences, corrected provider comparison, benchmark plan, graceful degradation |
| [OPENAPI_DRAFT.yaml](./OPENAPI_DRAFT.yaml) | OpenAPI 3.1 contract draft for inference (`/v1/*`), user workspace (`/api/v1/*`), admin (`/api/v1/admin/*`), and health endpoints |
| [DEPLOYMENT_AND_TESTING.md](./DEPLOYMENT_AND_TESTING.md) | Deployment profiles (Windows `D:` dev, CPU/cloud-only Compose, optional GPU worker), secrets/config rules, testing matrix, and Phase 1 exit gates |

## Approved Architecture Decision Records (ADRs)

| ID | Title | Status | Core Decision |
| :--- | :--- | :--- | :--- |
| [ADR-001](./adrs/ADR-001-auth-and-tenancy.md) | Authentication, Sessions & Multi-Tenancy | **Approved** | Argon2id, opaque HttpOnly cookie sessions + CSRF, SHA-256-hashed `aog_...` API keys, personal workspaces via `tenants` + `tenant_memberships`, invite-only signup |
| [ADR-002](./adrs/ADR-002-data-ownership.md) | Authoritative Data Ownership | **Approved** | PostgreSQL = authoritative durable store; Redis = ephemeral coordination/cache/broker; Qdrant = rebuildable vector index |
| [ADR-003](./adrs/ADR-003-llm-provider-abstraction.md) | LLM Provider Abstraction & Registry | **Approved** | Thin internal `LLMProvider` protocol + `OpenAICompatibleAdapter` + `ProviderRegistry` + `MockProvider`; no mandatory LiteLLM dependency |
| [ADR-004](./adrs/ADR-004-embedding-provider-abstraction.md) | Embedding Provider Abstraction | **Approved** | Lazy `EmbeddingProvider` protocol, optional local MiniLM, versioned Qdrant collections `{provider}_{model}_{dim}` |
| [ADR-005](./adrs/ADR-005-streaming-and-structured-output.md) | Streaming Chat vs. Structured JSON | **Approved** | OpenAI-compatible `/v1/chat/completions` streaming/free-form default; opt-in `response_format` structured JSON mode |
| [ADR-006](./adrs/ADR-006-optional-local-inference.md) | Optional Local Inference Architecture | **Approved** | Local Qwen2.5-1.5B runs as an optional HTTP worker; core gateway requires zero GPU, CUDA, PyTorch, or Transformers |
| [ADR-007](./adrs/ADR-007-semantic-cache-isolation.md) | Semantic Cache Tenant Isolation | **Approved** | Tenant-scoped semantic cache only by default; zero cross-tenant cache sharing |
| [ADR-008](./adrs/ADR-008-deployment-profiles-and-byok.md) | Deployment Profiles & BYOK Deferral | **Approved** | Pinned Docker Compose (CPU/cloud-only default + optional GPU overlay); BYOK deferred past V2.0 |

## Existing Assets Preserved & Reused

- Regex PII masking & multi-prototype intent classifier (`app/nlp.py`) → wrapped behind lazy DI + `EmbeddingProvider`.
- Atomic Redis Lua circuit breaker (`app/circuit_breaker.py`) → parameterized per `provider_id`.
- Input/output guardrails (`app/guardrail.py`) → inbound defense on all modes; JSON validation/retry on opt-in structured mode.
- Local Qwen2.5-1.5B engine (`app/local_ml.py`) → preserved as an optional standalone GPU worker.
- OpenTelemetry W3C propagation & attribute scrubbing (`app/tracing.py`) + Prometheus metrics (`app/metrics.py`) → extended with `tenant_id` / `provider_id` / token usage.
- Dark-theme React/TypeScript console (`ai-orchestrator-console/`) → evolved into role-separated `/app/*` and `/admin/*` routes.

## Cross-Cutting Phase 1–8 Sequence

1. **Phase 1:** Decouple imports/GPU, async PostgreSQL + Alembic, pinned Compose CPU baseline, split dependencies, basic CI.
2. **Phase 2:** Invite-only auth, personal tenants, RBAC, scoped API keys, atomic Lua rate limiting, fail-closed prod validation.
3. **Phase 3:** `LLMProvider` + `EmbeddingProvider` + `OpenAICompatibleAdapter` + per-provider breakers + `MockProvider` → run fair provider benchmark.
4. **Phase 4:** Authoritative Postgres conversations, tenant-filtered Qdrant cache, SSE streaming, token/cost metering, durable DLQ, cancellation & idempotency.
5. **Phase 5:** OpenAPI-generated TS client + `/app/*` User Workspace & `/admin/*` Operations Console.
6. **Phase 6:** Security audit, TLS Compose profile, 90-day retention worker, backup/restore drill, clean Ubuntu validation.
7. **Phase 7:** Multi-worker scale, load & chaos testing, documented SLOs.
8. **Phase 8:** Evaluation harness, A/B routing, cost optimization, optional BYOK & curated public knowledge collections.
