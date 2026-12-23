# Database Schema & ER Specification (PostgreSQL)

**Status:** Phase 0B Baseline (Alembic migration `0001` target for Phase 1)  
**Driver / Stack:** Async SQLAlchemy 2.x + `psycopg[binary,pool]` (async) + Alembic  
**Authoritative Rule (ADR-002):** PostgreSQL owns all durable application state. Redis holds ephemeral coordination/cache only; Qdrant holds rebuildable derived embeddings only.

> [!IMPORTANT]
> Never persist plaintext passwords, plaintext API keys, raw provider secrets, or unmasked PII in audit/DLQ metadata tables.

---

## 1. Entity-Relationship Diagram

```mermaid
erDiagram
    users ||--o{ tenant_memberships : "belongs to"
    tenants ||--o{ tenant_memberships : "has"
    users ||--o{ sessions : "owns"
    tenants ||--o{ sessions : "active scope"
    users ||--o{ invite_tokens : "creates"
    tenants ||--o{ api_keys : "owns"
    users ||--o{ api_keys : "created by"
    tenants ||--o| user_preferences : "configures"
    tenants ||--o{ conversations : "owns"
    users ||--o{ conversations : "owns"
    conversations ||--o{ messages : "contains"
    tenants ||--o{ usage_records : "billed/tracked"
    api_keys ||--o{ usage_records : "optional caller"
    conversations ||--o{ usage_records : "optional link"
    provider_configs ||--o{ usage_records : "served by"
    tenants ||--o{ routing_policies : "optional override"
    tenants ||--o{ audit_events : "optional scope"
    tenants ||--o{ dlq_events : "optional scope"
    tenants ||--o{ idempotency_keys : "scoped to"

    users {
        uuid id PK
        citext email UK
        text display_name
        text password_hash "Argon2id"
        boolean is_platform_admin
        text status "active|suspended|deleted"
        timestamptz created_at
        timestamptz updated_at
        timestamptz deleted_at
    }

    tenants {
        uuid id PK
        text slug UK
        text name
        text tenant_type "personal|organization"
        text status "active|suspended|deleted"
        integer rpm_limit
        integer tpm_limit
        bigint monthly_token_quota
        timestamptz created_at
        timestamptz deleted_at
    }

    tenant_memberships {
        uuid id PK
        uuid tenant_id FK
        uuid user_id FK
        text role "owner|admin|member"
        text status "active|revoked"
        timestamptz created_at
    }

    invite_tokens {
        uuid id PK
        text token_hash UK "SHA-256"
        citext email_hint
        uuid created_by_user_id FK
        uuid used_by_user_id FK
        boolean grant_platform_admin
        timestamptz expires_at
        timestamptz used_at
        timestamptz created_at
    }

    sessions {
        uuid id PK
        text token_hash UK "SHA-256"
        text csrf_token_hash "SHA-256"
        uuid user_id FK
        uuid active_tenant_id FK
        text user_agent_hash
        inet ip_prefix
        timestamptz expires_at
        timestamptz last_seen_at
        timestamptz revoked_at
        timestamptz created_at
    }

    api_keys {
        uuid id PK
        uuid tenant_id FK
        uuid created_by_user_id FK
        text label
        text key_prefix "e.g. aog_live_ab12"
        text key_hash UK "SHA-256"
        text_array scopes
        integer rpm_override
        timestamptz expires_at
        timestamptz last_used_at
        timestamptz revoked_at
        timestamptz created_at
    }

    provider_configs {
        uuid id PK
        uuid tenant_id FK "NULL = platform-owned (BYOK deferred)"
        text provider_key UK "e.g. groq_primary"
        text adapter_type "openai_compatible|local_worker|mock"
        text base_url
        text secret_env_ref "env var or secret-file ref ONLY"
        jsonb enabled_models
        jsonb capabilities_override
        text privacy_tier "local_private|zdr_verified|standard_no_train|training_allowed"
        boolean is_enabled
        integer priority
        timestamptz last_health_at
        text last_health_status
        timestamptz created_at
        timestamptz updated_at
    }

    routing_policies {
        uuid id PK
        uuid tenant_id FK "NULL = platform default"
        text name
        text privacy_mode "cloud_allowed|no_cache|local_only"
        jsonb provider_order
        jsonb rules_json
        boolean cache_enabled
        boolean is_active
        timestamptz created_at
        timestamptz updated_at
    }

    user_preferences {
        uuid id PK
        uuid tenant_id FK UK
        text default_model
        text privacy_mode "cloud_allowed|no_cache|local_only"
        text routing_preference "balanced|latency|cost|quality"
        jsonb ui_settings
        timestamptz updated_at
    }

    conversations {
        uuid id PK
        uuid tenant_id FK
        uuid user_id FK
        text title
        text default_model
        text privacy_mode
        boolean is_archived
        timestamptz created_at
        timestamptz updated_at
        timestamptz deleted_at
    }

    messages {
        uuid id PK
        uuid conversation_id FK
        uuid tenant_id FK
        integer seq_num
        text role "user|assistant|tool"
        text content "PII-masked before write if policy requires"
        boolean pii_detected
        text_array pii_types
        text provider_key
        text model_id
        jsonb metadata_json "non-secret routing metadata"
        timestamptz created_at
    }

    usage_records {
        uuid id PK
        text request_id UK
        text trace_id
        uuid tenant_id FK
        uuid user_id FK
        uuid api_key_id FK
        uuid conversation_id FK
        text provider_key
        text model_id
        text mode "chat|stream|structured"
        text outcome "success|error|cancelled|blocked"
        boolean cache_hit
        boolean pii_detected
        integer prompt_tokens
        integer completion_tokens
        integer cached_tokens
        integer total_tokens
        boolean tokens_estimated
        numeric estimated_cost_usd
        integer ttft_ms
        integer latency_ms
        text error_code
        timestamptz created_at
    }

    idempotency_keys {
        uuid id PK
        uuid tenant_id FK
        text key_hash UK
        text request_hash
        text status "in_progress|completed|failed"
        integer response_status
        jsonb response_body
        timestamptz expires_at
        timestamptz created_at
    }

    dlq_events {
        uuid id PK
        text task_id UK
        text trace_id
        uuid tenant_id FK
        text category
        text error_category
        text status "pending|retrying|retry_failed|resolved|discarded"
        integer retry_count
        integer max_retries
        double confidence
        text_array reasons
        text prompt_hash "SHA-256 prefix only"
        integer prompt_length
        boolean pii_detected
        text last_error
        timestamptz created_at
        timestamptz updated_at
        timestamptz expires_at
    }

    audit_events {
        uuid id PK
        uuid tenant_id FK
        uuid actor_user_id FK
        uuid actor_api_key_id FK
        text action "e.g. auth.login, key.created, dlq.retried"
        text resource_type
        text resource_id
        text outcome "success|denied|error"
        text trace_id
        jsonb details_json "strictly non-PII, non-secret"
        timestamptz created_at
    }
```

---

## 2. Constraints & Required Indexes

### Integrity Constraints
- `tenant_memberships`: `UNIQUE (tenant_id, user_id)`.
- `messages`: `UNIQUE (conversation_id, seq_num)`; `CHECK (role IN ('user', 'assistant', 'tool'))` — **never** accept persisted `system` role from untrusted history.
- `api_keys`: `CHECK (char_length(key_hash) = 64)` (SHA-256 hex); `revoked_at` marks revocation (never hard-deleted if linked to `usage_records`; `ON DELETE SET NULL` on `usage_records.api_key_id`).
- `provider_configs`: `secret_env_ref` stores **only** an environment variable name or secret-file path — **never** raw secret material. `UNIQUE (COALESCE(tenant_id, '00000000-0000-0000-0000-000000000000'::uuid), provider_key)` to prepare safely for future BYOK.
- `usage_records`: `CHECK (prompt_tokens >= 0 AND completion_tokens >= 0 AND total_tokens >= 0)`.
- `conversations` & `messages`: composite FK or explicit repository guard ensuring `messages.tenant_id == conversations.tenant_id`.

### Key Performance Indexes
- `sessions`: `(user_id, revoked_at)`, `(expires_at)` (cleanup worker).
- `api_keys`: `(tenant_id, revoked_at)`, `UNIQUE (key_hash)`.
- `conversations`: `(tenant_id, user_id, updated_at DESC) WHERE deleted_at IS NULL`.
- `messages`: `(conversation_id, seq_num ASC)`.
- `usage_records`: `(tenant_id, created_at DESC)`, `(created_at DESC)`, `(provider_key, created_at DESC)`, `(outcome, created_at DESC)`.
- `dlq_events`: `(status, created_at DESC)`, `(tenant_id, created_at DESC)`, `(expires_at)`.
- `audit_events`: `(tenant_id, created_at DESC)`, `(action, created_at DESC)`, `(created_at DESC)`.
- `idempotency_keys`: `(expires_at)`.

---

## 3. Data Retention & Deletion Policy

**Defaults (configurable via environment settings):**
- `AUDIT_RETENTION_DAYS=90` (`0` = unlimited in development)
- `DLQ_RETENTION_DAYS=90` (`0` = unlimited in development)
- `USAGE_RETENTION_DAYS=365` (aggregated billing/quota visibility; `0` = unlimited in dev)
- `IDEMPOTENCY_TTL_HOURS=24`
- `SESSION_IDLE_TTL_DAYS=14` / `SESSION_ABSOLUTE_TTL_DAYS=30`

**Deletion semantics:**
- **Conversation delete (`DELETE /api/v1/conversations/{id}`):**
  1. Soft-delete (`deleted_at = NOW()`) immediately hides conversation from API.
  2. Async Celery job purges: Redis hot-turn key, matching Qdrant points (`conversation_id` + `tenant_id` filter), then hard-deletes `messages` & `conversations` rows. `usage_records` remain with `conversation_id = NULL` (non-content accounting metadata).
- **Account / tenant deletion (admin or self-service):**
  1. Immediately revoke all `sessions` and `api_keys`.
  2. Purge Redis session keys and **all** Qdrant points with `tenant_id`.
  3. Anonymize/delete `users`, `conversations`, `messages`, `user_preferences`.
  4. Retain minimal non-PII `audit_events` / `usage_records` only up to configured retention window (with `user_id`/`tenant_id` tombstoned as configured).
- **Legacy migration note:** Existing `app/db_schema.sql` and legacy prototype tables (`request_audit_logs`, `dlq_audit_events`) MUST be preserved intact. Inspect existing DB state before running migrations; Phase 1.2 introduces V2 tables non-destructively via Alembic without dropping or overwriting legacy tables.

---

## 4. Migration Strategy

1. Use **Alembic** with async SQLAlchemy metadata in `alembic/` (introduced in Phase 1).
2. Every schema change requires both `upgrade()` and `downgrade()` verified in CI against an ephemeral PostgreSQL instance.
3. No runtime `CREATE TABLE` DDL inside FastAPI request paths or startup handlers in staging/production.
4. Initial bootstrap admin + invite token generation happens via an explicit CLI command (`python -m app.cli create-admin` / `create-invite`), never hardcoded passwords.
