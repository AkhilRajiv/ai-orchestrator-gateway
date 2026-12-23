# Legacy Compatibility & Regression Checklist (V1 Prototype → V2)

**Purpose:** Protect all working Phase 1–6 capabilities throughout Phase 1–5 refactoring.  
Every sub-stage must keep applicable items passing or explicitly document any intentional change, reason, and replacement plan.

---

## Core Functional Checklist

- [ ] **API & Frontend Compatibility**
  - Existing `/health`, `/ready`, `/metrics`, `/api/v1/chat`, `/api/v1/observability/*`, and `/api/v1/dlq/*` contracts preserved while V2 routes are added alongside.
  - Legacy unauthenticated `/api/v1/chat` permitted **only** when `ALLOW_LEGACY_UNAUTH_CHAT=true` in local development; blocked/forbidden in `staging` and `production`.
  - React console (`ai-orchestrator-console/`) passes `tsc -b`, `eslint .`, and `vite build`.
- [ ] **Existing Backend Test Suite**
  - All **65** Phase 1–6 unit/regression tests remain passing (`python -m unittest discover -s tests -v`).
- [ ] **PII Detection & Masking (`app/nlp.py`)**
  - Email (trailing punctuation preserved), credit cards (13–19 digits, unformatted & formatted, matched before phones), SSN-like identifiers, international & Indian 10-digit mobiles (`[6-9]\d{9}`).
  - PII prompts always bypass global cache/Qdrant lookup & storage and never leak raw PII to Redis, Celery, DLQ, logs, or OTel spans.
- [ ] **Intent Classification & Follow-Up Detection (`app/nlp.py`)**
  - Canonical intent taxonomy (`financial_policy`, `technical_support`, `general_chat`).
  - `EMBEDDING_MODE=local_minilm`: multi-prototype MiniLM classifier (held-out benchmark baseline 23/24 clear prompts).
  - `EMBEDDING_MODE=disabled`: lightweight rule-based fallback classifier with **zero** model download or ML import.
  - Follow-up detection bypasses semantic cache when active conversation history exists.
- [ ] **Semantic Caching & Retrieval (`app/cache.py`, Qdrant)**
  - Two-tier exact hit (`>= 0.90`) and near-match RAG (`0.75–0.89`) preserved when embeddings + Qdrant are enabled.
  - Degrades gracefully (zero crash, live inference continues) when `EMBEDDING_MODE=disabled` or Qdrant is unreachable.
- [ ] **Local / Cloud Inference Routing (`app/router.py`, `app/local_ml.py`)**
  - Local `Qwen/Qwen2.5-1.5B-Instruct` preserved as optional capability (`LOCAL_INFERENCE_ENABLED=true`; moves to optional HTTP worker in Phase 3 / ADR-006).
  - Core gateway imports & starts cleanly with `LOCAL_INFERENCE_ENABLED=false` (no GPU, CUDA, PyTorch, or Transformers required).
  - Cloud fallback respects privacy lock (no PII leaked to disallowed cloud tiers) and never double-calls cloud provider within one request.
- [ ] **Circuit Breakers & Fallback Handling (`app/circuit_breaker.py`)**
  - Atomic Redis Lua `CLOSED` → `OPEN` → `HALF-OPEN` (single canary probe lease) → `CLOSED`.
  - Graceful fallback payloads on provider failure / local inference error / disabled local engine.
- [ ] **Celery Tasks & DLQ (`app/tasks.py`, `app/dlq.py`)**
  - Async audit/cache task works with W3C OTel trace context propagation.
  - Skips Qdrant write gracefully when `allow_cache=False` or `prompt_embedding is None`.
  - PII-safe DLQ metadata, atomic Lua update/delete, retry lock idempotency, in-place `retry_failed` update.
  - **Preserved legacy Redis DLQ records (`legacy_e70707a9d6fe`, `legacy_31ca528d37c0`) untouched.**
- [ ] **Observability, Tracing & Monitoring (`app/metrics.py`, `app/observability.py`, `app/tracing.py`)**
  - Prometheus metrics (`orchestrator_*`), `bypassed_followup`, honest Groq runtime status separated from circuit breaker state.
  - OpenTelemetry W3C context propagation & sensitive attribute scrubbing.
  - `/metrics` restricted to internal Docker network by default; bearer auth enforced when `METRICS_REQUIRE_AUTH=true`.
  - Grafana provisioning & Alertmanager `default_noop` receiver preserved.

## Intentional Changes & Deferrals Log

| Phase | Change | Reason | Replacement / Mitigation |
| :---: | :--- | :--- | :--- |
| 1.1 | `GROQ_API_KEY` default changed from required to `""` | Gateway must boot with zero hardcoded provider keys (ADR-003) | Optional provider config; `ProviderRegistry` in Phase 3 |
| 1.1 | `EMBEDDING_MODE` defaults to `"disabled"` (CPU/CI safe); `"local_minilm"` used in local dev when model exists | Zero model downloads / ML imports on minimal CPU/CI startup (ADR-004) | Lightweight `RuleBasedIntentClassifier` fallback; full MiniLM when `EMBEDDING_MODE=local_minilm` |
| 1.1 | `LOCAL_INFERENCE_ENABLED` defaults to `False` | Core gateway must not require GPU, CUDA, PyTorch, or Transformers (ADR-006) | Enable via `.env` on RTX 4050 dev host; optional HTTP worker in Phase 3 |
| 1.1 | Legacy `app/db_schema.sql` preserved untouched | Protect any existing prototype schema/data | New V2 tables added non-destructively via Alembic in Phase 1.2 |
| 1.1 | `ALLOW_LEGACY_UNAUTH_CHAT` dev-only toggle added | Prevent accidental unauthenticated `/api/v1/chat` in staging/production | Fails closed when `APP_ENV` is `staging` or `production` |
