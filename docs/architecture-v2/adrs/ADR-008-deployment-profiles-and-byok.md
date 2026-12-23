# ADR-008: Deployment Profiles & BYOK Deferral

- **Status:** Approved (2026-12-23)
- **Scope:** Infrastructure, packaging, CI/CD, and provider credential management

## Context & Problem

Current Compose files use `:latest` image tags (5 of 6 services in `docker-compose.yml`), `requirements.txt` mixes CPU/API packages with `torch==2.5.1`, Windows `D:` cache paths appear in runtime defaults, and full application image builds have not been verified in CI. Additionally, storing user-supplied provider keys (BYOK) adds major KMS/encryption and SSRF risk before the core platform exists.

## Options Considered

1. **Kubernetes + managed cloud services now**
2. **Managed PaaS only**
3. **Pinned single-host Docker Compose (CPU/cloud default + optional GPU overlay) + defer BYOK**

## Decision

Adopt **Option 3**:
- Pin exact image tags (and digest-pin for production releases) across all Compose services and Dockerfiles.
- Split Python dependencies into `requirements-core.txt` (zero GPU/ML) and `requirements-local-ml.txt` (optional worker/embeddings).
- Define three documented deployment profiles:
  1. **`dev-local`** (Windows `D:` venv/caches + WSL2/Docker Desktop for infra) — no hardcoded Windows paths baked into Linux images.
  2. **`self-hosted-cpu`** (default portable Docker Compose: Gateway, Celery worker, Postgres, Redis, Qdrant, Frontend, Prometheus/Grafana optional profile, TLS reverse proxy) — **zero GPU, zero model download**.
  3. **`self-hosted-hybrid`** (`self-hosted-cpu` + optional GPU worker overlay profile).
- Validation progression: Windows + WSL2/Docker Desktop first, then clean Ubuntu Linux VM validation.
- **BYOK (user-supplied provider API keys): Deferred past V2.0.** All V2.0 provider credentials are managed by the deployment operator via environment variables or mounted secret files. Reserve nullable `tenant_id` on `provider_configs` (`NULL` = platform-owned) so BYOK fits cleanly later without schema breakage.

## Rationale

Avoids premature Kubernetes operational complexity and KMS/encryption risk while delivering a genuinely reproducible, low-cost, clean-machine deployment path.

## Consequences & Trade-offs

- **Positive:** Fast reproducible builds, clean Ubuntu portability, low hosting cost, smaller security surface in V2.0.
- **Negative:** Single-host SPOF until multi-node HA is added later; users share deployment provider quotas (governed by per-tenant limits).

## Reconsideration Conditions

Revisit Kubernetes / managed DBs when multi-node scaling or HA SLAs justify it (Phase 7+). Revisit BYOK in Phase 8 once KMS/envelope encryption, SSRF egress controls, and key rotation are specified.
