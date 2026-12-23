# Phase 1 Sign-Off Report — Architecture V2 Foundation

**Date:** 2026-12-23  
**Branch:** `main` (uncommitted working tree; no commits or pushes performed)  
**Overall Phase 1 Status:** **READY FOR CI EXECUTION & PHASE 2 APPROVAL** *(with documented live-runtime verifications still pending)*

---

## 1. Completed Phase 1.1–1.4 Scope

| Sub-Stage | Outcome | Key Artifacts |
| :--- | :--- | :--- |
| **1.1 — Import & GPU Decoupling** | Removed eager import-time loading of `sentence_transformers`, Qdrant, Redis, and `LocalInferenceEngine`; added `APP_ENV`, optional `GROQ_API_KEY`, `EMBEDDING_MODE`, `LOCAL_INFERENCE_ENABLED`, `ALLOW_LEGACY_UNAUTH_CHAT`, `METRICS_REQUIRE_AUTH`/`METRICS_AUTH_TOKEN`, fail-closed `staging`/`production` validators, and `RuleBasedIntentClassifier` fallback. | `app/config.py`, `app/nlp.py`, `app/cache.py`, `app/local_ml.py`, `app/router.py`, `app/tasks.py`, `app/observability.py`, `app/main.py`, `tests/test_phase1_1_decoupling.py` |
| **1.2 — Async PostgreSQL & Alembic** | Added SQLAlchemy 2.x declarative base, lazy pooled async engine/session factory, URL normalization & credential redaction, all 15 V2 models, Alembic config/env (strictly excluding legacy tables `request_audit_logs` & `dlq_audit_events`), migration `0001_initial_v2_schema.py`, and non-blocking `/health/live` + `/health/ready` (`asyncio.to_thread` for sync Qdrant). | `app/db/{__init__,base,session,models}.py`, `alembic.ini`, `alembic/{env.py,script.py.mako}`, `alembic/versions/0001_initial_v2_schema.py`, `tests/test_phase1_2_db_and_health.py` |
| **1.3 — CPU-Only Docker & Split Deps** | Split `requirements-core.txt` (zero GPU/ML) vs `requirements-local-ml.txt`, kept legacy `requirements.txt` intact, converted `Dockerfile.backend` to multi-stage CPU-only non-root build with `/health/live`, removed active `./hf_cache` mount from default Compose overlay. | `requirements-core.txt`, `requirements-local-ml.txt`, `Dockerfile.backend`, `docker-compose.yml`, `docker-compose.app.yml`, `tests/test_phase1_3_docker_and_deps.py` |
| **1.4 — CI Workflow & Audit** | Audited Phase 1.1–1.3 for clean CPU-only CI issues — caught unconditional `import torch` in `tests/test_phase1_stabilization.py` and guarded `TestLocalMlHelpers` with `@unittest.skipUnless(_HAS_TORCH, ...)`. Upgraded `docker-compose.yml` from minor-only tags to Docker-Hub-verified exact patch tags. Added 4-job GitHub Actions CI workflow. | `.github/workflows/ci.yml`, `docker-compose.yml`, `tests/test_phase1_stabilization.py`, `tests/test_phase1_4_ci_and_tags.py`, `docs/architecture-v2/PHASE_1_SIGNOFF.md` |

---

## 2. Final Architecture & Dependency Boundaries

- **`requirements-core.txt`:** FastAPI, Uvicorn, Pydantic v2, pydantic-settings, python-dotenv, httpx, requests, numpy, redis, celery, qdrant-client, groq, `SQLAlchemy>=2.0.36,<3.0`, `alembic>=1.14,<2.0`, `psycopg[binary,pool]>=3.2,<4.0`, `greenlet>=3.1,<4.0`, Prometheus, OpenTelemetry. **Zero** `torch`/`transformers`/`sentence-transformers`/`accelerate`/`triton`/`cuda`.
- **`requirements-local-ml.txt`:** Optional `torch==2.5.1`, `transformers==5.9.0`, `accelerate==1.13.0`, `sentence-transformers==5.5.1` (used only on GPU worker or `EMBEDDING_MODE=local_minilm`).
- **Legacy preserved intact:** `requirements.txt`, `app/db_schema.sql`, `app/database.py`, `ai-orchestrator-console/Dockerfile`, and `.env` (never read/modified).
- **Exact patch-version Docker image defaults (Docker Hub verified; local cache NOT inspected while daemon stopped):**
  - `qdrant/qdrant:${QDRANT_IMAGE_TAG:-v1.15.4}`
  - `redis:${REDIS_IMAGE_TAG:-7.4.0-alpine3.20}`
  - `prom/prometheus:${PROMETHEUS_IMAGE_TAG:-v3.14.0}`
  - `grafana/grafana:${GRAFANA_IMAGE_TAG:-13.4.0}`
  - `prom/alertmanager:${ALERTMANAGER_IMAGE_TAG:-v0.28.0}`
  - `postgres:${POSTGRES_IMAGE_TAG:-16.8-alpine}`

> **Warning for local dev volumes:** Because Docker Desktop was stopped, local cached tags could not be checked. Inspect `docker images` before running `docker compose up` against existing `grafana_data` or `orchestrator_redis` so containers/data aren't replaced unintentionally.

---

## 3. Verification Results: Local vs. CI-Only

### Executed Locally (PASS)

| Check | Exact Result |
| :--- | :--- |
| Python AST syntax check (`*.py`, `app/*.py`, `app/db/*.py`, `alembic/*.py`, `alembic/versions/*.py`, `tests/*.py`) | **PASS** — `AST OK: 36 files` |
| CI workflow YAML parse (`.github/workflows/ci.yml`) | **PASS** — 4 jobs: `backend`, `postgres-migrations`, `frontend`, `docker` |
| Full backend unit test suite (`python -m unittest discover -s tests -v`) | **PASS** — **`Ran 89 tests in 12.041s — OK`** (65 legacy + 24 new Phase 1 tests) |
| Offline CPU-only subprocess import (`app.main`, zero keys/GPU/ML libs/DB/Redis) | **PASS** — zero `torch`/`transformers`/`sentence_transformers` imported |
| `docker compose config --quiet` (base, base+app, base+app+`postgres`) | **PASS** — all 3 exited `0` (Docker Compose `v5.1.4`) |
| Frontend TypeScript (`tsc -b`) | **PASS** — `TSC EXIT: 0` |
| Frontend ESLint (`eslint .`) | **PASS** — `ESLINT EXIT: 0` |
| Frontend Vite build (`npm.cmd run build`) | **PASS** — `BUILD EXIT: 0` (`built in 11.54s`, 1890 modules) |
| `git diff --check` | **PASS** — `DIFF_CHECK_EXIT=0` (LF/CRLF warnings only) |

### CI-Only / NOT YET EXECUTED

| Check | Status | Reason |
| :--- | :--- | :--- |
| GitHub Actions workflow execution (`.github/workflows/ci.yml`) | **NOT RUN** | No commit/push performed per safety rules |
| Live `pip install -r requirements-core.txt` resolution on Linux Python 3.12 | **NOT RUN** | Local package install not approved; awaits CI run or approval |
| Real PostgreSQL `alembic upgrade head -> downgrade base -> upgrade head` + legacy table coexistence | **NOT RUN** | `sqlalchemy`/`alembic`/`psycopg` not installed in local `D:` venv; mocked/AST tested only |
| Live `docker build -f Dockerfile.backend` & `/health/live` container smoke test | **NOT RUN** | Docker daemon stopped; image pulls not approved |
| Live Redis/Qdrant/Celery/RTX 4050 E2E re-run | **NOT RE-RUN IN PHASE 1** | Services stopped during Phase 1 (last live-verified in Phases 3–5) |

---

## 4. Regression Protection Summary

Against [REGRESSION_CHECKLIST.md](file:///d:/projects/ai-orchestrator/docs/architecture-v2/REGRESSION_CHECKLIST.md):
- All 65 legacy unit/regression tests pass unchanged in intent (3 legacy stub helpers updated solely to opt into `LOCAL_INFERENCE_ENABLED=True` + `EMBEDDING_MODE="local_minilm"` and pre-warm stubbed classifier; `TestLocalMlHelpers` guarded with `@unittest.skipUnless(_HAS_TORCH, ...)` for CPU-only CI).
- PII detection/masking, prompt guardrails, canonical intent taxonomy, follow-up detection, semantic cache bypass rules, hybrid routing, Redis Lua circuit breakers, Celery/DLQ idempotency, Prometheus metrics, honest Groq status, and OpenTelemetry attribute scrubbing remain intact.
- Legacy `app/db_schema.sql` and `app/database.py` remain untouched and protected by `alembic/env.py` `include_object`.

---

## 5. Known Limitations & Risks Before Phase 2

1. **Unverified live CI execution:** First push to GitHub (or approved local Docker/pip run) will confirm exact PyPI resolution of `numpy==2.4.6` + `SQLAlchemy`/`alembic`/`psycopg[binary,pool]`/`greenlet` on `python:3.12-slim` and real Alembic `upgrade -> downgrade -> upgrade`.
2. **Windows `psycopg` async event loop:** Running `alembic` directly on Windows with `psycopg` async may require `WindowsSelectorEventLoopPolicy` (Linux CI uses `epoll` natively).
3. **Grafana major tag jump (`13.4.0`):** If existing local `grafana_data` came from an older Grafana v11/v12 release, pin `GRAFANA_IMAGE_TAG` to match the local cached image before starting Compose.
4. **Still unauthenticated by default in `development`:** `ALLOW_LEGACY_UNAUTH_CHAT=true` remains active in `development` (and is forbidden in `staging`/`production`). Phase 2 replaces this with real auth, RBAC, and API keys.
5. **Local `D:` venv lacks `argon2-cffi`, `sqlalchemy`, `alembic`, `psycopg[binary,pool]`:** Needed before live Phase 2 testing on Windows.
6. **Non-superuser PostgreSQL roles:** Migration `0001_initial_v2_schema.py` runs `CREATE EXTENSION IF NOT EXISTS citext`. Official Docker/CI superuser roles permit this; managed/production non-superuser DB roles require a DBA to pre-create `citext`.
7. **Pre-commit audit fixes applied:** Overrode inherited HTTP `/health/live` healthcheck on `celery-worker` in `docker-compose.app.yml` (Celery serves no HTTP port) and switched `postgres-migrations` inline scripts in `.github/workflows/ci.yml` to unbreakable single-quoted Python heredocs.

---

## 6. Explicit Phase 1 Acceptance Checklist

- [x] `import app.main` succeeds offline with zero API keys, GPU, ML imports, or DB/Redis I/O.
- [x] `requirements-core.txt` contains zero ML/GPU packages; `requirements-local-ml.txt` isolates them; legacy `requirements.txt` preserved.
- [x] Multi-stage CPU-only `Dockerfile.backend` with non-root `USER appuser` and `/health/live` healthcheck.
- [x] Non-blocking `/health/live` and `/health/ready` (`asyncio.to_thread` for sync Qdrant probe).
- [x] All 15 V2 models & Alembic `0001_initial_v2_schema.py` implemented without touching legacy tables/files.
- [x] Exact patch-version image defaults in `docker-compose.yml` (zero `:latest` tags).
- [x] 4-job GitHub Actions CI workflow (`.github/workflows/ci.yml`) authored and YAML-validated.
- [x] 89/89 local backend tests + frontend `tsc -b` / `eslint` / `vite build` pass.
- [ ] **Pending live verification:** GitHub Actions CI first run (or approved local Docker + ephemeral Postgres migration run).

**Recommended next step:** Commit/push Phase 1 (when you're ready) so GitHub Actions executes all 4 CI jobs on clean Linux runners, verify the green live Alembic + Docker build results, and then approve starting **Phase 2 (Identity, Invite-Only Auth, Personal Tenants, RBAC & Scoped API Keys)**.
