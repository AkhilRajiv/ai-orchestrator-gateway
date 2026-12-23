# ADR-001: Authentication, Sessions, and Multi-Tenancy

- **Status:** Approved (2026-12-23)
- **Deciders:** Project owner
- **Scope:** V2.0 (5–50 invited users; no public open registration)

## Context & Problem

The Phase 1–6 prototype has no user authentication, fails open in `verify_admin_access()` when `ADMIN_API_KEY` is empty (`app/dlq.py`), exposes `/api/v1/chat`, `/api/v1/observability/*`, and `/metrics` publicly, and trusts client-supplied `session_id` values (`app/main.py`), allowing any caller to read or poison another user's Redis conversation memory.

## Options Considered

1. **Opaque server-side sessions + hashed API keys + personal `tenants`**
2. **Short-lived JWTs + rotating refresh tokens + hashed API keys**
3. **External IdP (Clerk / Auth0 / Keycloak)**
4. **Full multi-member organization RBAC + invitations immediately**

## Decision

Adopt **Option 1**:
- **Passwords:** Argon2id hashing (`argon2-cffi`).
- **Browser authentication:** Opaque random session token stored as SHA-256 hash in PostgreSQL `sessions` (optionally cached in Redis), sent via `HttpOnly`, `SameSite=Lax`, `Secure` (when `APP_ENV != development`) cookie, paired with double-submit/synchronizer **CSRF protection** on state-changing cookie requests.
- **API authentication:** Scoped API keys formatted `aog_<env>_<prefix>_<secret>`, stored as **SHA-256 hash only** in `api_keys`; raw key displayed once at creation.
- **Tenancy:** `tenants` + `tenant_memberships` schema from day one. Each invited/registered user receives one personal workspace (`tenant_type = 'personal'`, `role = 'owner'`).
- **Onboarding (V2.0):** **Invite-only** (admin-created invite tokens or CLI bootstrap) for 5–50 users; no public open registration endpoint.
- **Fail-closed default:** When `APP_ENV=production` or `staging`, startup aborts if admin bootstrap/secret configuration is missing or weak. All non-health endpoints require valid authentication by default.

## Rationale

JWT revocation, logout, and role updates require server-side state anyway, neutralizing JWT's main advantage while adding signing-key rotation and refresh-race complexity. Opaque sessions give instant revocation, keep tokens out of `localStorage`, and map cleanly to `TenantContext`. Modeling `tenants` + `tenant_memberships` upfront prevents a breaking schema migration when teams are added later.

## Consequences & Trade-offs

- **Positive:** Instant session/key revocation, minimal attack surface, no third-party IdP dependency, zero future `user_id` → `tenant_id` rewrite.
- **Negative:** One fast session lookup per browser request (cached in Redis when enabled). No built-in SAML/OIDC or MFA in V2.0.
- **Mitigation:** `AuthContext` decouples downstream routes from the login mechanism.

## Reconsideration Conditions

Revisit if V2 expands to public open registration (add email verification, CAPTCHA, signup quotas), enterprise SSO (add OIDC adapter issuing the same `sessions`), or multi-member org teams (enable invite UI using existing `tenant_memberships`).
