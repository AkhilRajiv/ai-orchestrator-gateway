# Deployment Profiles, Configuration & Testing Strategy

**Status:** Phase 0B Baseline (implements ADR-006, ADR-008)  
**Rollout Order:** Windows + WSL2/Docker Desktop (`D:` drive dev) → Clean Ubuntu Linux VM

---

## 1. Deployment Profiles

| Profile | Services Included | GPU / PyTorch / Model Downloads? | Primary Use |
| :--- | :--- | :---: | :--- |
| **`dev-local`** | Native Python venv (`D:\projects\ai-orchestrator\venv`) + Vite dev server + Compose infra (`postgres`, `redis`, `qdrant`, optional `prometheus`/`grafana`) | **Optional** (`EMBEDDING_MODE=local_minilm` or `disabled`; optional local Qwen worker) | Daily development & hardware benchmarking |
| **`self-hosted-cpu`** *(default Compose)* | Pinned **Gateway** (CPU-only) + **Celery Worker** + **PostgreSQL** + **Redis** + **Qdrant** + **Frontend** (Nginx) + **Caddy/TLS** (prod overlay). Optional `monitoring` profile for Prometheus/Grafana/Alertmanager | **NO** — zero CUDA, zero PyTorch, zero Transformers, zero HF download | Clean Ubuntu VM, CI smoke tests, cloud-only deployments |
| **`self-hosted-hybrid`** | `self-hosted-cpu` + `gpu-worker` Compose profile (Ollama, vLLM, or optional `local_ml` Qwen2.5-1.5B HTTP worker) | **Yes** (isolated inside worker container/host only) | Deployments with dedicated local GPU privacy tier |

### Portability & D: Drive Rule
- **Windows developer machine:** Keep Python venv, `HF_HOME`, `TORCH_HOME`, `qdrant_data`, `postgres_data`, `redis_data`, `node_modules`, and Docker WSL storage on **`D:`** via local `.env` / shell env vars.
- **Linux containers & Compose files:** Zero hardcoded `D:\` paths, drive letters, or developer-specific container assumptions. All paths are relative (`./postgres_data`) or Linux container paths (`/models/hf_cache`).

---

## 2. Dependency Split & CPU-Only Build Contract

- **`requirements-core.txt`:** FastAPI, Uvicorn, Pydantic v2, pydantic-settings, SQLAlchemy 2.x (async), `psycopg[binary,pool]`, Alembic, `argon2-cffi`, `redis`, `celery`, `qdrant-client`, `httpx`, `prometheus-client`, OpenTelemetry API/SDK. **No `torch`, `transformers`, `sentence-transformers`, `accelerate`, or `groq` required.**
- **`requirements-local-ml.txt`:** Optional extra used **only** by the standalone local Qwen HTTP worker or `EMBEDDING_MODE=local_minilm` (`torch`, `transformers`, `accelerate`, `sentence-transformers`).
- **Image pinning:** Every Compose service and Dockerfile base image uses an explicit version tag (replacing today's `:latest` tags on `qdrant`, `redis`, `prometheus`, `grafana`, and `alertmanager`).

---

## 3. Configuration & Secrets Contract

- **No mandatory provider API key at startup:** Gateway boots cleanly with `MockProvider` (dev/test) or any configured `provider_configs` entry.
- **Confirmed Phase 1 defaults:**
  - `ALLOW_LEGACY_UNAUTH_CHAT=true` allowed **only** in `development`/`test` (must be `false` in `staging`/`production`, fail closed).
  - `EMBEDDING_MODE=disabled` for minimal CPU/CI images; `EMBEDDING_MODE=local_minilm` for local dev when model is already cached on `D:`.
  - `LOCAL_INFERENCE_ENABLED=false` for CPU/cloud gateway images; enable explicitly on GPU dev hosts until Phase 3 moves local Qwen to an HTTP worker.
  - `/metrics` restricted to internal Docker network by default; require bearer token (`METRICS_REQUIRE_AUTH=true` + `METRICS_AUTH_TOKEN`) when exposed externally.
  - Inspect currently cached local Docker image versions before pinning tags in Phase 1.3 (do not pull images solely to inspect versions).
  - Verify active GA Gemini model IDs directly in AI Studio immediately before Phase 3 benchmarking.
- **Secret references only:** Provider keys live in environment variables or mounted Docker secret files (`/run/secrets/...`), referenced by name in `provider_configs.secret_env_ref` — never stored plaintext in PostgreSQL or frontend bundles.
- **Environment separation:** `APP_ENV=development | test | staging | production`.
- **Retention defaults:** `AUDIT_RETENTION_DAYS=90`, `DLQ_RETENTION_DAYS=90`, `USAGE_RETENTION_DAYS=365` (`0` = unlimited in `development`).
- **Trusted proxy configuration:** `TRUSTED_PROXY_IPS` configures `X-Forwarded-For` parsing so rate limiting uses the real client IP behind Nginx/Caddy without trusting spoofed headers.
- **Auth rate-limit failure policy:** `AUTH_RATE_LIMIT_FAIL_CLOSED` defaults to `false` in `development`/`test` (fails open on Redis errors for offline local dev) and is **forced `true`** in `staging`/`production` (returns HTTP `503` if Redis is unavailable).
- **DLQ admin authentication policy:** In `staging`/`production`, `/api/v1/dlq` fails closed with HTTP `503` when `ADMIN_API_KEY` is unset (never anonymous).
- **Observability authentication policy:** `OBSERVABILITY_REQUIRE_AUTH` defaults to `false` in `development`/`test` and is **forced `true`** in `staging`/`production` — `/api/v1/observability/*` requires either a valid `X-API-Key` matching `ADMIN_API_KEY` or an authenticated platform-admin session/API key (`401`/`403`).
- **Multi-tab CSRF policy:** `CSRF_SECRET_KEY` (>= 32 chars) is **required** in `staging`/`production` (fail closed at startup). Browser CSRF tokens are derived via HMAC-SHA256 bound strictly to `(session_id, sessions.csrf_token_hash)` so concurrent browser tabs stay synchronized without invalidating each other; session revocation or re-login invalidates the token immediately.
- **Compose port binding:** `docker-compose.yml` and `docker-compose.app.yml` bind infrastructure and backend ports to `127.0.0.1` by default (`INFRA_BIND_HOST`, `BACKEND_BIND_HOST`) so production deployments expose traffic only through a TLS reverse proxy (Caddy/Nginx).

### First-Administrator Bootstrap Procedure (Fresh Deployment)

Public self-registration and hardcoded default admin passwords are disabled. On a fresh PostgreSQL database after running `alembic upgrade head`:

1. Set `DATABASE_URL` (via deployment `.env` or secret mount) and run the operator-only CLI inside the backend container or host environment:
   ```bash
   python -m app.cli bootstrap-admin --email admin@example.com --display-name "Platform Admin"
   ```
   For non-interactive automation, pipe the password over stdin (never pass it as a CLI flag):
   ```bash
   printf '%s\n' "$INITIAL_ADMIN_PASSWORD" | python -m app.cli bootstrap-admin \
     --email admin@example.com --display-name "Platform Admin" --password-stdin
   ```
2. The command acquires a PostgreSQL `pg_advisory_xact_lock`, creates the first `is_platform_admin=true` user, personal workspace tenant, owner membership, preferences, and `system.admin_bootstrapped` audit event in a single transaction, and **refuses** any subsequent bootstrap attempt.
3. Unset any temporary password variable after bootstrap.
4. Sign in via `POST /api/v1/auth/login` (or the `/login` UI) and issue invitations via `POST /api/v1/invites` / `POST /api/v1/admin/invites`, or run `python -m app.cli create-invite --email user@example.com --role member`.
5. Note on legacy endpoints: `/api/v1/dlq` currently uses `ADMIN_API_KEY` (`X-API-Key`, fail-closed in `staging`/`production`) and `/api/v1/observability/*` remains platform-level telemetry; unifying them under session RBAC is scheduled for later phases.

---

## 4. Testing Pyramid & Required Release Evidence

| Level | Scope | Runs In |
| :--- | :--- | :--- |
| **Unit** | Config validation, PII masking, heuristic classifier, `LLMProvider`/`EmbeddingProvider` normalization, CSRF/key hashing, policy engine, idempotency | Every PR (zero network/GPU/DB) |
| **Contract** | Shared `LLMProvider` test suite run against `MockProvider` (CI), `OpenAICompatibleAdapter` (live optional), and local worker (optional) | Every PR (mock) + Phase 3 (live) |
| **Integration** | Real ephemeral PostgreSQL (Alembic up/down/up), Redis (Lua rate limit & breakers), Qdrant (tenant-filtered cache), Celery worker | Every PR via CI service containers |
| **Security / Isolation** | Unauthenticated 401, wrong-scope 403, non-admin 403, forged `tenant_id`, cross-tenant conversation/cache/key/DLQ access (`404`), CSRF rejection, fail-closed prod startup | Every PR + Phase 6 review |
| **End-to-End (Browser)** | Playwright: invite accept → login → create API key → streaming chat → usage increment → export/delete conversation → admin views health/DLQ/audit | Phase 5+ |
| **Resilience & Chaos** | Provider 429/5xx/timeout, SSE disconnect cancellation, Qdrant/Redis/Celery/Postgres outage vs graceful degradation matrix | Phase 4 & Phase 7 |
| **Deployment Acceptance** | Clean CPU Compose build & boot on Ubuntu VM (zero GPU, zero HF download), backup (`pg_dump` + Qdrant snapshot) & restore drill | Phase 6 |

---

## 5. Phase 1 Implementation Plan, Dependencies & Exit Criteria

Phase 1 starts **only after** Phase 0B sign-off.

### Deliverables
1. **Dependency & Import Decoupling:**
   - Remove import-time side effects from `app/nlp.py`, `app/cache.py`, `app/tasks.py`, and `app/main.py`.
   - Move runtime objects into an explicit lifespan-managed `AppState` / dependency container.
   - Make `GROQ_API_KEY` optional; add `APP_ENV` and `EMBEDDING_MODE=disabled|local_minilm|openai_compatible`.
   - Split `requirements-core.txt` vs `requirements-local-ml.txt` (keep existing `requirements.txt` temporarily until verified).
2. **Async PostgreSQL Foundation + Alembic:**
   - Add async SQLAlchemy 2.x engine/pool (`app/db/`) replacing per-call blocking connections in new V2 paths.
   - Create Alembic migration `0001_initial_v2_schema` implementing all tables/indexes from [DATABASE_SCHEMA.md](./DATABASE_SCHEMA.md).
   - Add non-blocking `/health/live` and `/health/ready` endpoints (moving sync Qdrant probe off event loop).
3. **Pinned Reproducible Compose Baseline & CI:**
   - Pin all image versions in `docker-compose.yml` (preserving existing data volumes — **no `-v`/recreation of legacy Redis**).
   - Add CPU-only Compose build target verifying `Dockerfile.backend` with `requirements-core.txt`.
   - Add `.github/workflows/ci.yml` running Python lint/AST/unit tests, Alembic up/down/up against ephemeral Postgres, frontend `tsc -b`/`eslint`/`build`, and CPU-only Docker image build.

### Dependencies
- Phase 0B ADRs + schema + OpenAPI sign-off (this package).
- Existing Phase 1–6 tests must continue passing without regressing current prototype behavior while V2 foundation is wired in alongside it.

### Measurable Phase 1 Exit Gates
- [ ] `import app.main` succeeds with PostgreSQL, Redis, Qdrant, GPU, and all API keys absent/offline.
- [ ] `alembic upgrade head && alembic downgrade -1 && alembic upgrade head` passes cleanly against a fresh PostgreSQL container.
- [ ] CPU-only gateway Docker image builds with **zero** `torch`/`transformers` packages and **zero** model downloads, and passes `GET /health/live` (`200`).
- [ ] All 65 existing backend tests pass + new Phase 1 tests cover lazy DI, `APP_ENV=production` fail-closed config validation, and async DB pool connectivity.
- [ ] Frontend `tsc -b`, `eslint`, and `vite build` remain green (`exit 0`).
- [ ] GitHub Actions CI passes on a clean Linux runner.
