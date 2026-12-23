# ADR-007: Tenant-Scoped Semantic Cache Isolation

- **Status:** Approved (2026-12-23)
- **Scope:** Qdrant semantic caching, RAG lookup, and privacy boundaries

## Context & Problem

The existing Qdrant collection (`orchestrator_cache`) stores points globally with zero `tenant_id` or `user_id` fields, relying exclusively on regex PII masking (`app/nlp.py`) to prevent cross-user leakage. Regex masking cannot reliably detect person names, street addresses, proprietary source code, internal business facts, or confidential context.

## Options Considered

1. **Automated PII-gated global cache (current prototype)**
2. **Tenant-scoped semantic cache only by default (zero cross-tenant sharing)**
3. **Tenant-scoped cache + admin-curated public FAQ collection**

## Decision

Adopt **Option 2 for V2.0**:
- Every Qdrant search and upsert **MUST** require an explicit `TenantContext` and enforce a mandatory payload filter:
  `tenant_id == ctx.tenant_id` (plus optional `user_id == ctx.user_id` when personal-scope isolation is enabled, and `cache_schema_version` / `embedding_model` match).
- **No cross-tenant global cache sharing** is enabled in V2.0.
- Cache lookup and write are additionally **bypassed** when any of the following hold:
  - PII is detected in the prompt,
  - Request/tenant sets `privacy_mode = no_cache` or `local_only` with caching disabled,
  - Prompt is a session-dependent follow-up turn,
  - Request sets `cache_control: no-store` / opts out of caching,
  - Response failed guardrails, errored, was cancelled, or fell below quality threshold.
- Conversation or tenant deletion schedules cascading removal of matching Qdrant points by `conversation_id` / `tenant_id`.

## Rationale

Privacy-by-construction eliminates an entire class of critical cross-tenant data leak vulnerabilities that regex classifiers cannot prevent reliably.

## Consequences & Trade-offs

- **Positive:** Zero accidental cross-tenant response exposure; straightforward deletion and audit compliance.
- **Negative:** Lower cache hit rate compared to sharing answers across unrelated tenants (cache still speeds up repeated queries within a tenant).

## Reconsideration Conditions

May add an explicit, **separate read-only collection** (`public_kb`) populated solely by reviewed admin curation (Option 3) in Phase 8 — never by auto-promoting user prompts.
