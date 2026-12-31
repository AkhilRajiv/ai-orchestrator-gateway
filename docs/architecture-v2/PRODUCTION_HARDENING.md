# Phase 7 — Production Security & Self-Hosted Deployment Hardening

This guide documents the security controls implemented in Phase 7 for self-hosted, zero-cost (`₹0`) production deployments of the Universal AI Response Orchestrator Gateway.

## 1. Enforced Application Security Controls

| Control | Implementation | Production Behavior |
| :--- | :--- | :--- |
| **Per-tenant RPM & TPM** | [app/auth/dependencies.py](../../app/auth/dependencies.py), [app/openai_api.py](../../app/openai_api.py) | Atomic Redis Lua scripts enforce per-key RPM (`RATE_LIMIT_PER_MINUTE`), tenant-wide RPM (`TENANT_RATE_LIMIT_PER_MINUTE` — cannot be bypassed by creating extra API keys), and tenant-wide TPM token-budget reservation + reconciliation (`TENANT_TOKEN_LIMIT_PER_MINUTE`). Returns `429` with `Retry-After: 60`; **fails closed with `503`** when Redis is unavailable. |
| **Atomic legacy IP rate limiting** | [app/main.py](../../app/main.py) | Uses atomic Redis Lua `INCR` + `EXPIRE` (`check_atomic_rate_limit`) instead of non-atomic separate commands, keys on `get_trusted_client_ip()`, returns `Retry-After: 60`, and **fails closed with `503`** when Redis is unavailable in staging/production (or `RATE_LIMIT_FAIL_CLOSED=true`). |
| **DLQ RBAC + CSRF protection** | [app/dlq.py](../../app/dlq.py) | `verify_dlq_access` requires either constant-time `X-API-Key` (`ADMIN_API_KEY`) or an authenticated `Permission.PLATFORM_ADMIN` session/API key. Cookie mutations (`POST`/`DELETE`) enforce Origin + CSRF validation via `resolve_request_auth`; API-key mutations require `admin:write` scope. Raw Redis/Celery exception text is redacted from responses. |
| **Metrics & debug endpoints** | [app/main.py](../../app/main.py), [app/config.py](../../app/config.py) | `/metrics` **fails closed** in staging/production (`503` if `METRICS_AUTH_TOKEN` unset, `401` on invalid/missing Bearer token) unless `METRICS_ALLOW_UNAUTH_INTERNAL=true` is explicitly opted in on an isolated scrape network. `/docs`, `/redoc`, and `/openapi.json` are disabled by default in staging/production (`ENABLE_API_DOCS`). |
| **Forwarded-header trust boundary** | [app/auth/dependencies.py](../../app/auth/dependencies.py) | `get_trusted_client_ip()` ignores `X-Forwarded-For` and `X-Real-IP` unless the direct peer matches `TRUSTED_PROXY_IPS` (default empty). Trusted chains are parsed right-to-left stopping at malformed entries or the first untrusted IP. |
| **Security response headers** | [app/main.py](../../app/main.py), [deploy/nginx/nginx.conf](../../deploy/nginx/nginx.conf) | Sets `X-Content-Type-Options: nosniff`, `X-Frame-Options: DENY`, `Referrer-Policy: no-referrer`, and `Cache-Control: no-store` on `/metrics`, `/api/v1/*`, and `/v1/*` (plus HSTS at the TLS proxy). |

## 2. Outbound Egress & DNS Rebinding Boundary

Application-level validation in [app/providers/security.py](../../app/providers/security.py) provides **two defense-in-depth layers**:
1. **Static URL validation (`validate_provider_base_url`):** Requires HTTPS by default, rejects alternate IPv4 encodings (decimal/hex/octal/abbreviated), blocks loopback/private/link-local/CGNAT (`100.64.0.0/10`)/multicast/reserved IPs and localhost variants, and enforces port-scoped `host:port` allowlisting for approved local-private workers.
2. **Pre-connect DNS validation (`resolve_and_validate_provider_host`):** Enabled automatically in `OpenAICompatibleAdapter` in staging/production (`PROVIDER_DNS_EGRESS_CHECK=true`, `transport is None`) off the event loop via `asyncio.to_thread()`. Rejects hostnames whose DNS answers include prohibited internal/metadata IPs.

> **Important limitation:** Application-level URL validation and pre-connect DNS checks **cannot eliminate TOCTOU DNS rebinding alone**, because the underlying HTTP client performs its own connection lookup. Production self-hosted deployments **MUST** enforce outbound egress restrictions at the container/host firewall boundary using [deploy/nftables.egress.conf.example](../../deploy/nftables.egress.conf.example) (blocking `10.0.0.0/8`, `172.16.0.0/12`, `192.168.0.0/16`, `169.254.0.0/16`, `100.64.0.0/10`, `127.0.0.0/8`, and restricting egress to TCP/443 plus any explicitly approved local-private worker `IP:port`).

## 3. Self-Hosted TLS & Reverse-Proxy Deployment

Use the pinned production overlay [docker-compose.prod.yml](../../docker-compose.prod.yml) alongside the base Compose files:

```powershell
# 1. Provide TLS certificates at ./deploy/certs/fullchain.pem and ./deploy/certs/privkey.pem
#    (e.g., Let's Encrypt on public domains or a local self-signed cert for staging).
# 2. Supply required production secrets via environment / secret manager (never commit .env).
# 3. Validate merged Compose config:
docker compose -f docker-compose.yml -f docker-compose.app.yml -f docker-compose.prod.yml --profile postgres config --quiet
# 4. Deploy:
docker compose -f docker-compose.yml -f docker-compose.app.yml -f docker-compose.prod.yml --profile postgres up -d --build
```

Key properties of `docker-compose.prod.yml` + `deploy/nginx/nginx.conf`:
- **Zero host ports exposed** on `postgres`, `redis`, `qdrant`, `prometheus`, `alertmanager`, `grafana`, `backend`, or `frontend` (`!reset []`). Only `proxy` (`nginx:1.27.4-alpine`) exposes `80` (301 redirect) and `443` (TLS 1.2/1.3).
- **`internal: true` Docker network** isolates database, cache, vector store, and monitoring from outbound internet access.
- **Explicit proxy trust:** `uvicorn` runs with `--proxy-headers --forwarded-allow-ips ${TRUSTED_PROXY_IPS:-172.29.0.0/24}` (never `*`), matching the `edge` bridge subnet.
- **External path blocks:** Nginx returns `403` for `/metrics`, `/docs`, `/redoc`, `/openapi.json`, and `/health/ready`, sets `proxy_buffering off` for SSE streaming on `/v1/`, and caps request body size at `1m`.
- **Safe access logs:** Nginx logs `$request_method $uri $status $body_bytes_sent` without query strings, cookies, or `Authorization` headers.
- **Required secrets:** `DATABASE_URL`, `CSRF_SECRET_KEY` (≥32 chars), `ADMIN_API_KEY`, `METRICS_AUTH_TOKEN`, and explicit HTTPS `CORS_ALLOWED_ORIGINS`.

## 4. Remaining Operational Notes

- In Windows hybrid dev setups, keep `APP_ENV=development` locally so offline/local services stay convenient; staging and production always fail closed.
- Run `alembic upgrade head` explicitly against PostgreSQL before enabling traffic; never run destructive resets against persistent volumes.
- `docker-compose.prod.yml` uses `nginx:1.27.4-alpine` (open-source, ₹0); no paid cloud load balancers or services are required.
- Live `nginx:1.27.4-alpine` config/TLS/SSE/header/log validation results and remaining Linux/build prerequisites are documented in [PHASE_9_DEPLOYMENT_VALIDATION.md](PHASE_9_DEPLOYMENT_VALIDATION.md).
