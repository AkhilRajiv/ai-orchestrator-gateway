# Tenant Isolation, Authentication & Security Specification

**Status:** Phase 0B Baseline (implements ADR-001, ADR-002, ADR-007)  
**Target Scale:** Invite-only V2.0 (5–50 users; no public open registration)

---

## 1. Immutable `TenantContext`

Every authenticated request resolves **once** at the FastAPI dependency boundary to an immutable context object:

```python
@dataclass(frozen=True)
class TenantContext:
    user_id: UUID
    tenant_id: UUID
    role: Literal["owner", "admin", "member"]
    is_platform_admin: bool
    auth_type: Literal["session", "api_key"]
    scopes: frozenset[str]
    api_key_id: UUID | None
    request_id: str
    trace_id: str
```

**Non-negotiable rule:** `user_id`, `tenant_id`, `role`, and `scopes` are **NEVER** read from request JSON bodies, query strings, or custom headers like `X-Tenant-Id` (unless a future multi-workspace switcher validates membership against PostgreSQL first).

---

## 2. Authentication & Session Rules

1. **Invite-Only Onboarding:** No open `POST /register` endpoint in V2.0. Admin creates single-use `invite_tokens` (SHA-256 hashed, expiry e.g. 7 days). Invite redemption creates `users` + personal `tenants` + `tenant_memberships(role="owner")`.
2. **Passwords:** Argon2id (`argon2-cffi`), min length 12 chars, breached/common-password check optional. Never logged or returned.
3. **Browser Sessions:**
   - Random 32-byte CSPRNG token → SHA-256 hashed in PostgreSQL `sessions`.
   - Cookie: `aog_session`, `HttpOnly`, `SameSite=Lax`, `Path=/`, `Secure=True` whenever `APP_ENV != "development"`.
   - **CSRF Protection:** Every state-changing cookie-authenticated request (`POST`/`PUT`/`PATCH`/`DELETE`) must present a matching `X-CSRF-Token` header verified with `hmac.compare_digest` against the session's `csrf_token_hash`. API-key (`Authorization: Bearer`) requests do not use cookies and are exempt from CSRF.
4. **API Keys:**
   - Format: `aog_<env>_<8-char-prefix>_<32-byte-urlsafe-secret>`.
   - Stored as **SHA-256 hash only**; raw key returned **once** on creation (`POST /api/v1/keys`).
   - Least-privilege scopes: `chat:invoke`, `models:read`, `conversations:rw`, `usage:read`, `admin:read`, `admin:write`.
   - `last_used_at` updates debounced (e.g., max once per 60s per key) to avoid write amplification.
5. **Fail-Closed Production Startup Checks (`APP_ENV=staging|production`):**
   Startup **MUST abort** if any of the following hold:
   - `CORS_ALLOWED_ORIGINS` contains `*` or is empty.
   - `SESSION_COOKIE_SECURE` is `false`.
   - `DATABASE_URL` or `REDIS_URL` is missing.
   - Placeholder strings (`change-me-in-env`, `<SET_STRONG_PASSWORD>`) appear in critical secrets.
   - Empty `ADMIN_API_KEY` fallback (legacy bypass removed completely once ADR-001 RBAC is active).

---

## 3. Authorization & RBAC Matrix

| Route Family | Auth Required | Allowed Principal / Scope |
| :--- | :---: | :--- |
| `/health/live`, `/health/ready` | No | Public liveness/readiness (minimal payload, zero secrets/URLs/stack traces) |
| `/metrics` | Yes (internal network or admin bearer) | Prometheus scrape token or restricted private network interface |
| `/api/v1/auth/login`, `/api/v1/auth/accept-invite` | No | Rate-limited strictly by trusted client IP |
| `/api/v1/auth/logout`, `/api/v1/auth/me` | Session | Authenticated session |
| `/v1/models` | Yes | Session OR API key (`models:read`) — returns only models allowed for tenant |
| `/v1/chat/completions` | Yes | Session OR API key (`chat:invoke`) |
| `/api/v1/keys/*` | Session (recommended) | Tenant `owner`/`admin` (scoped strictly to `ctx.tenant_id`) |
| `/api/v1/conversations/*` | Yes | Session OR API key (`conversations:rw`), filtered by `tenant_id` + `user_id` |
| `/api/v1/usage/*` | Yes | Session OR API key (`usage:read`), filtered by `ctx.tenant_id` |
| `/api/v1/preferences` | Session | Tenant `owner`/`admin` |
| `/api/v1/admin/*` (users, invites, providers, policies, DLQ, observability, audit) | Yes | **`is_platform_admin == True`** (or API key with `admin:read`/`admin:write`). Deny-by-default (`403`) for all other users; **every mutation emits an `audit_events` row**. |

**Anti-enumeration rule:** Accessing another tenant's resource ID (conversation, API key, DLQ item) returns `404 Not Found` (not `403`) so IDs cannot be probed.

---

## 4. Cross-Store Tenant Isolation Rules

| Subsystem | Isolation Mechanism | Mandatory Guard |
| :--- | :--- | :--- |
| **PostgreSQL** | Every tenant-owned repository method requires `tenant_id: UUID` | Queries always include `WHERE tenant_id = :tenant_id`. Integration tests verify cross-tenant read/write/delete fail with `404`. |
| **Redis — Rate limits** | `rl:{tenant_id}:{key_id_or_anon}:min` (atomic Lua token bucket) | Prevents one user from exhausting another's quota. Login/invite routes use `rl:ip:{trusted_client_ip}` via trusted proxy headers only. |
| **Redis — Session turn cache** | `sess_hot:{tenant_id}:{conversation_id}` | Key always includes `tenant_id`. Validated against Postgres ownership before reading. |
| **Redis — Circuit breakers** | `cb:{provider_id}:state|failures|cooldown_until|probe_lock` | Provider-scoped (not tenant-scoped, since provider outage affects deployment), never leaking tenant data. |
| **Qdrant** | Payload fields: `tenant_id`, `user_id`, `conversation_id`, `embedding_model`, `cache_schema_version` | Mandatory `Filter(must=[FieldCondition(key="tenant_id", match=MatchValue(value=str(ctx.tenant_id)))])` inside wrapper; raw client never exposed to routes. **Zero cross-tenant global cache (ADR-007).** |
| **Celery tasks** | Serialized task envelope carries `tenant_id`, `user_id`, `conversation_id`, `trace_id`, `_otel_context` | Workers re-verify `allow_cache` & `pii_detected` flags; never promote PII/follow-up/cancelled outputs to Qdrant. |
| **DLQ** | PostgreSQL `dlq_events` scoped by `tenant_id` (nullable only for system tasks) | Never stores raw prompt, response body, or embedding for PII requests; API returns `prompt_hash` + `prompt_length` + safe metadata only. Admin access audited. |
| **Logs & OTel traces** | Structured JSON logs + `app/tracing.py` attribute scrubber | Log `trace_id`, `request_id`, `tenant_id`, `provider_id`, `model_id`, token counts, latency, error code. **Never** log prompts, responses, cookies, API keys, passwords, or auth headers. |

---

## 5. Privacy Modes & Explicit Cloud/Local Routing Policies

Because regex PII masking (`app/nlp.py`) cannot catch names, addresses, proprietary source code, or confidential context, privacy enforcement combines **best-effort PII detection** with **explicit tenant/request privacy modes**:

| Privacy Mode | Allowed Provider Privacy Tiers | Semantic Cache | Conversation Persistence |
| :--- | :--- | :--- | :--- |
| **`cloud_allowed`** (default for non-sensitive) | `local_private`, `zdr_verified`, `standard_no_train` (blocks `training_allowed` unless explicitly permitted by admin) | Tenant-scoped cache allowed **only if** no PII detected & non-follow-up | Persisted in Postgres (masked if PII detected) |
| **`no_cache`** | Same as `cloud_allowed` (respects `provider_configs.privacy_tier`) | **Bypassed** (lookup + write disabled) | Persisted only if `store=true` |
| **`local_only`** | **`local_private` ONLY** (never calls cloud providers) | Tenant-scoped local cache allowed if non-PII (configurable) | Persisted in Postgres |

**Interaction with PII detection:**
- When `detect_and_mask_pii()` flags structured PII (`EMAIL`, `CARD`, `SSN`, `PHONE`):
  1. Mask text before sending to **any** provider, Redis, or Postgres.
  2. Force `allow_cache = False` (bypass Qdrant lookup + write).
  3. If a `local_private` provider is registered and healthy, route to it preferentially. If no local provider is registered, enforce the tenant's policy: fail closed (`422` / policy block) in `local_only` mode, or allow **masked** cloud inference only on `zdr_verified` / `standard_no_train` providers — **never** on `training_allowed` endpoints (such as unconfigured free-tier hosts).

---

## 6. Idempotency & Request Cancellation

- **Idempotency (`Idempotency-Key` header):** Optional on non-streaming `POST /v1/chat/completions` and mutating admin ops (`dlq/retry`). Stored hashed in PostgreSQL `idempotency_keys` scoped to `(tenant_id, key_hash)` with `request_hash`.
  - Same key + same payload while `in_progress` → `409 Conflict`.
  - Same key + same payload after `completed` → replay stored response without re-invoking provider.
  - Same key + different payload → `422 Unprocessable Entity`.
- **Cancellation:** Streaming and non-streaming handlers watch `await request.is_disconnected()` / cancel the `asyncio.Task` wrapping `httpx.AsyncClient`. On disconnect:
  - Abort upstream HTTP stream immediately (`close()` / cancel context).
  - Do **not** write partial output to Qdrant cache or trigger fallback retry.
  - Record `usage_records` with `outcome = "cancelled"` and any tokens already emitted/estimated.
- **No blind retries:** Do not retry non-idempotent requests after partial streamed output has been sent to the client.
