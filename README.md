# Universal AI Response Orchestrator Gateway (Hybrid Edition)

An enterprise-style hybrid AI orchestration gateway combining **local RTX 4050 GPU inference (`Qwen/Qwen2.5-1.5B-Instruct`)** with **Groq Cloud fallback**, **order-safe PII masking**, **prompt-injection & JSON schema guardrails**, **multi-prototype intent classification**, **two-tier Qdrant semantic caching/RAG**, **Redis conversational memory & atomic Lua circuit breaker**, **Celery auditing & PII-safe DLQ**, **Prometheus / Grafana / Alertmanager**, **OpenTelemetry tracing**, and a **React + TypeScript console**.

> See [docs/TECHNICAL_DESIGN.md](docs/TECHNICAL_DESIGN.md) for architecture trade-offs, privacy controls, and interview-ready design rationale.

## Architecture Overview

```mermaid
flowchart TD
    UI["React Console (Vite, :5173)<br/>Command Center | Observability | DLQ | Architecture"]
    API["FastAPI Gateway (:8000)<br/>CORS (outermost) -> Rate Limit -> OTel Trace"]
    IG["Input Guardrail<br/>Prompt-Injection Regex"]
    PII["PII Masking (app/nlp.py)<br/>Email, Card, SSN, Phone"]
    CLS["Multi-Prototype Classifier<br/>all-MiniLM-L6-v2 (CPU, 1 pass)"]
    CACHE["Qdrant (:6333)<br/>0.90 Exact Hit / 0.75 RAG<br/>(Bypassed for PII & follow-ups)"]
    MEM["Redis (:6379)<br/>Session Memory (latest 3 pairs)<br/>Rate Limit | Lua Breaker | DLQ"]
    RTR["Hybrid Router<br/>Privacy Lock | Load Balance | Confidence"]
    GPU["Local RTX 4050<br/>Qwen2.5-1.5B-Instruct (BF16)<br/>Single-flight lock"]
    GROQ["Groq Cloud API<br/>(openai/gpt-oss-20b verified)"]
    OG["Output Guardrail<br/>Fence strip + Pydantic JSON"]
    CEL["Celery Worker<br/>Async Cache Audit + W3C OTel"]
    MON["Prometheus (:9090) -> Grafana (:3000)<br/>+ Alertmanager (:9093)"]
    PG["Optional PostgreSQL<br/>(PII-free audit logs)"]

    UI --> API --> IG --> PII --> CLS
    CLS --> CACHE
    MEM --> RTR
    CLS --> RTR
    RTR --> GPU
    RTR --> GROQ
    GPU --> OG
    GROQ --> OG
    OG --> MEM
    OG --> CEL
    CEL --> CACHE
    CEL --> MEM
    API --> MON
    API -. optional .-> PG
```

## Key Features & Request Lifecycle

1. **Defense & Tracing:** CORS wraps rate limiting (so `429` includes CORS headers); `/health`, `/ready`, `/metrics`, docs, `/api/v1/observability/*`, and `/api/v1/dlq/*` are exempt from chat rate limits. Every request receives a real OpenTelemetry span and `X-Trace-Id` / `X-Process-Time-Sec` headers. Unhandled exceptions return a generic `500` with `trace_id` (no stack traces or secrets).
2. **Input Guardrail & PII Masking:** Blocks prompt-injection patterns; masks emails (preserving punctuation), 13–19 digit cards (before phones so unformatted 16-digit cards never leak trailing digits), SSNs, and Indian/international phone numbers.
3. **Intent Classification & Follow-Up Detection:** L2-normalized multi-prototype `all-MiniLM-L6-v2` embeddings with margin-based ambiguity detection (`is_ambiguous`) and anaphoric follow-up detection (`is_followup`).
4. **Two-Tier Semantic Cache (with Privacy Bypass):** Qdrant exact hit (`>= 0.90`) bypasses inference; near-miss (`0.75–0.89`) injects grounding context. **PII prompts and active follow-ups** bypass lookup, RAG injection, and global cache storage. Qdrant outages gracefully degrade to live inference.
5. **Conversational Memory:** Strict `session_id` validation (`^[A-Za-z0-9_-]{1,64}$`). Reads tail turns (`lrange -6 -1`), deduplicates consecutive repeats, trims oldest turns to `SESSION_HISTORY_MAX_CHARS=1800`, and passes native `user`/`assistant` chat-template roles (untrusted turns never enter `system`).
6. **Hybrid Router & Circuit Breaker:** PII forces local GPU. Cloud offload uses `GROQ_MODEL` with explicit timeout (`15s`). Atomic Redis Lua circuit breaker enforces `CLOSED`/`OPEN`/single-probe `HALF-OPEN`; `groq_failed_in_request` prevents duplicate Groq calls. Redis outages fail safe to local GPU.
7. **Confidence & Guardrails:** `NaN`, `+inf`, `-inf`, and invalid positive log-probs fail conservatively (`0.01`). Local `bfloat16` transition scores cast to `float32` before NumPy. Markdown fences are stripped consistently; truncated JSON triggers repair retry.
8. **Async Auditing & DLQ:** Celery executes background Qdrant caching and PII-safe DLQ insertion with W3C OpenTelemetry trace propagation. Retried failures update the existing DLQ record atomically in place (no duplicates). Optional `ADMIN_API_KEY` protects `/api/v1/dlq/*` via `X-API-Key`.

## Verified Benchmark Summary

### Held-Out Intent Classification (30 unseen prompts, no overlap with 25-prompt dev set)
- **Overall clear standalone accuracy:** **`23/24 (95.8%)`**
  - `general_chat`: `8/8 (100.0%)`
  - `technical_support`: `7/8 (87.5%)`
  - `financial_policy`: `8/8 (100.0%)`
- **Ambiguous flagged:** `3/3 (100%)`
- **Follow-ups flagged:** `3/3 (100%)`
- **Confusion matrix (rows=actual, cols=predicted):**
  - `general_chat`: `[8, 0, 0]`
  - `technical_support`: `[0, 7, 1]` *(`"How do I resolve a git merge conflict cleanly?"` → `financial_policy`, `conf=0.133`, `margin=0.027`)*
  - `financial_policy`: `[0, 0, 8]`

### Controlled Latency Benchmarks (RTX 4050 Laptop 6GB, Windows host + Docker infra)
| Endpoint / Operation | Samples | Median | p95 |
|---|---:|---:|---:|
| `GET /health` | 10 | `13.03 ms` | `28.54 ms` |
| `GET /ready` | 10 | `24.14 ms` | `44.44 ms` |
| `GET /api/v1/dlq` | 10 | `5.04 ms` | `29.13 ms` |
| `GET /api/v1/observability/health` | 10 | `268.78 ms` | `317.82 ms` |
| `GET /api/v1/observability/summary` | 10 | `312.73 ms` | `388.10 ms` |
| `POST /api/v1/chat` (Qdrant exact cache hit) | 5 | `37.85 ms` | `65.11 ms` |
| `POST /api/v1/chat` (3-way concurrent cache hit) | 3 | `91.9 ms` | `109.5 ms` |
| `POST /api/v1/chat` (local Qwen2.5-1.5B, Phase 4) | single runs | `4.48–7.44 s` | — |
| Groq live completion (`openai/gpt-oss-20b`, direct) | 1 | `0.576 s` | — |

VRAM: `0 MiB` baseline → `3207 MiB` model loaded → `3607 MiB / 6141 MiB` active inference.

## API Reference

| Method | Path | Purpose |
|---|---|---|
| `GET` | `/health` | Liveness check |
| `GET` | `/ready` | Real Redis ping + Qdrant readiness (`200` / `503`) |
| `GET` | `/metrics` | Prometheus scrape endpoint |
| `POST` | `/api/v1/chat` | Main hybrid orchestration endpoint |
| `GET` | `/api/v1/observability/summary` | Live Prometheus registry snapshot, GPU, CB, traces |
| `GET` | `/api/v1/observability/metrics` | Structured `orchestrator_*` metrics |
| `GET` | `/api/v1/observability/health` | Live dependency health matrix |
| `GET` | `/api/v1/dlq` | Paginated, PII-safe DLQ list (`X-API-Key` if `ADMIN_API_KEY` set) |
| `POST` | `/api/v1/dlq/{task_id}/retry` | Idempotent Celery re-audit retry (`202`/`409`/`422`) |
| `DELETE` | `/api/v1/dlq/{task_id}` | Atomic single-record acknowledgement/delete |

## Setup Guide (Fresh Developer Machine / D: Drive Layout)

### Prerequisites
- Python 3.12+ (virtual environment at `D:\projects\ai-orchestrator\venv`)
- Node.js 20+ (frontend deps at `D:\projects\ai-orchestrator\ai-orchestrator-console\node_modules`)
- Docker Desktop (WSL disk image verified at `D:\Docker\DockerDesktopWSL`)
- Optional NVIDIA GPU with CUDA 12.1 for local RTX inference

### 1. Environment Configuration
```powershell
Copy-Item .env.example .env
# Fill in GROQ_API_KEY, GROQ_MODEL=openai/gpt-oss-20b, GRAFANA_ADMIN_PASSWORD
# Keep HF_HOME=D:\projects\ai-orchestrator\hf_cache and TORCH_HOME=D:\projects\ai-orchestrator\hf_cache\torch
```

### 2. Python & Frontend Dependencies
```powershell
# Only on a fresh machine (install PyTorch CUDA wheel separately for GPU):
.\venv\Scripts\pip.exe install -r requirements.txt
Push-Location ai-orchestrator-console; npm ci; Pop-Location
```

### 3. Start Infrastructure (Docker Compose)
```powershell
docker compose up -d
# Optional PostgreSQL audit store:
docker compose --profile postgres up -d
```
*(Optional full-container overlay `docker-compose.app.yml` is provided for `backend`, `celery-worker`, and `frontend` using `Dockerfile.backend` and `ai-orchestrator-console/Dockerfile`. It is config-validated only and not live-built on this host to avoid pulling extra base images onto C:.)*

### 4. Start Backend, Celery Worker & Frontend
```powershell
# Terminal 1 — FastAPI
.\venv\Scripts\uvicorn.exe app.main:app --host 0.0.0.0 --port 8000

# Terminal 2 — Celery worker
.\venv\Scripts\celery.exe -A app.tasks worker --loglevel=info --pool=solo

# Terminal 3 — React console
cd ai-orchestrator-console
npm run dev
```

### 5. Verify Health & Run Tests
```powershell
curl http://127.0.0.1:8000/ready
curl http://127.0.0.1:8000/api/v1/observability/health

# Backend unit & regression suite
$env:PYTHONDONTWRITEBYTECODE="1"
.\venv\Scripts\python.exe -m unittest discover -s tests -v

# Frontend checks
cd ai-orchestrator-console
npx tsc -b
npm run lint
npm run build
```

### 6. Shutdown & Persistent Data Backups
- Stop Uvicorn, Celery, and Vite with `Ctrl+C`.
- Stop containers safely **without `-v`**: `docker compose stop` (never run `docker compose down -v` or `docker volume prune` if preserving data!).
- Persistent directories on D: to back up: `qdrant_data/`, `hf_cache/`, `prometheus_data/`, `grafana_data/`, and `postgres_data/` (if enabled).

## Troubleshooting
- **Groq `404 model_not_found`:** Set `GROQ_MODEL=openai/gpt-oss-20b` (or `qwen/qwen3.8-27b`) in `.env` and restart FastAPI.
- **Prometheus target `down`:** Ensure Uvicorn binds `--host 0.0.0.0` so `host.docker.internal:8000` is reachable from Docker.
- **Grafana credentials:** Set `GRAFANA_ADMIN_PASSWORD` in `.env` (default fallback is `change-me-in-env`).
- **Optional PostgreSQL:** Requires `POSTGRES_ENABLED=true`, `DATABASE_URL`, `docker compose --profile postgres up -d`, and `psycopg[binary]`.
- **Optional OTLP tracing:** Local SDK + W3C Celery propagation work out of the box; set `OTEL_EXPORTER=otlp`, `OTEL_EXPORTER_OTLP_ENDPOINT`, and install `opentelemetry-exporter-otlp-proto-http` to export to Jaeger/Tempo.

## Known Limitations
- Browser UI click-through automation was not executed (Chrome remote debugging was not enabled).
- Full containerized `backend`/`celery-worker`/`frontend` Docker image builds were config-validated (`docker compose config --quiet`), not built/run.
- `orchestrator_redis` runs without a host bind mount in the current live session to avoid recreating it and wiping existing in-memory keys (including the 2 legacy DLQ records).
- Small 1.5B local model may conflate unrelated prior-turn facts on negative-recall questions (no cross-session leakage occurs).
