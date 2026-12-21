# Technical Design Document — Universal AI Response Orchestrator Gateway (Hybrid Edition)

## 1. Why Hybrid Local + Cloud Inference?
- **Privacy:** Prompts containing PII (email, card, SSN, phone) are masked and strictly locked to the local RTX 4050 (`Qwen/Qwen2.5-1.5B-Instruct`) so sensitive content never leaves the host or enters global semantic caches.
- **Availability:** Cloud fallback (`Groq`) handles traffic spikes (when the local GPU lock is held) and ambiguous/underspecified queries when healthy. If Groq fails or trips the circuit breaker, traffic seamlessly fails over to the local GPU.
- **Cost & Latency:** Clear standalone prompts execute locally with zero per-token API spend; repeated non-PII prompts bypass inference entirely via Qdrant (`~0.07s`).

## 2. Why Redis and Qdrant Serve Different Responsibilities
- **Redis** stores fast, mutable operational state: sliding-window IP rate limits, short-TTL conversational session turns, atomic Lua circuit-breaker state (`CLOSED`/`HALF-OPEN`/`OPEN`), Celery broker queues, and Dead Letter Queue records.
- **Qdrant** stores high-dimensional semantic vectors (384-d `all-MiniLM-L6-v2`, cosine distance) for two-tier caching (`>= 0.90` exact hit, `0.75–0.89` RAG near-miss). Mixing vector similarity search into Redis or operational locks into Qdrant would degrade both correctness and maintainability.

## 3. Why Semantic Caching Needs Privacy Controls
- Redacted prompts like `"What is my order status for [REDACTED_EMAIL]?"` lose entity identity. Serving a cached response across users would leak another user's answer or return wrong data.
- **Rules enforced:**
  1. PII-detected prompts bypass Qdrant lookup, skip RAG injection, and pass `allow_cache=False` to Celery (no global upsert, no raw prompt stored in DLQ).
  2. Active conversational follow-ups (`is_followup=True` with non-empty session history) bypass global cache lookup/RAG and pass `allow_cache=False` so session-dependent answers (`"FastAPI"`) are never returned to unrelated users.

## 4. Circuit Breaker Design (Preventing Repeated Cloud Failures)
- Implemented in [app/circuit_breaker.py](file:///d:/projects/ai-orchestrator/app/circuit_breaker.py) using **atomic Redis Lua scripts**:
  - `CLOSED → OPEN` once failures reach `threshold` (3) within a 60s sliding window.
  - `OPEN → HALF-OPEN` after `cooldown_seconds` (300s), atomically granting a **single** time-bounded `probe_lock` lease (`SET NX EX`). Concurrent requests stay blocked while the canary executes.
  - Canary success resets `CLOSED` and clears counters; canary failure fast-trips back to `OPEN`.
  - Missing `cooldown_key` safely recovers instead of staying stuck `OPEN` permanently.
  - Inside a single request, `HybridRouter` tracks `groq_failed_in_request` so a Rule 2 load-balance failure never triggers a second Groq attempt in Rule 3.

## 5. Session Memory & Isolation
- `ChatRequest.session_id` is validated against `^[A-Za-z0-9_-]{1,64}$`, preventing Redis key injection (e.g. targeting `rate_limit:*` or `dead_letter_queue`).
- Redis stores `User: ...` / `AI: ...` turns under `session:{session_id}` (trimmed to latest 10 messages, 1h TTL).
- Reads pull from the tail (`lrange -6 -1`), parse into chronological `user`/`assistant` pairs via `parse_session_messages()`, strip malformed/orphan entries and consecutive duplicates, and enforce `SESSION_HISTORY_MAX_CHARS=1800`.
- Prior turns are injected as native `user`/`assistant` chat-template messages — **never** concatenated into the `system` role, and any attacker `role: "system"` entry is rejected.

## 6. Why Local GPU Inference Is Serialized
- `Qwen/Qwen2.5-1.5B-Instruct` in `bfloat16` uses `~3.2 GB` of the RTX 4050's `6 GB` VRAM at rest (`~3.6 GB` active).
- Concurrent `model.generate()` calls on a single shared PyTorch model instance across threads risk state corruption and CUDA OOM spikes.
- Both `SEMAPHORE_LIMIT=1` and an internal `threading.Lock()` in `LocalInferenceEngine` enforce strict single-flight execution. Saturation and queue depth are exposed through single-writer Prometheus gauges (`orchestrator_gpu_active_tasks`, `orchestrator_gpu_queued_requests`, `orchestrator_gpu_saturation`).

## 7. Key Trade-Offs
| Decision | Benefit | Trade-Off |
|---|---|---|
| Local 1.5B model (`Qwen2.5-1.5B-Instruct`) | Fits 6 GB VRAM, fast boot, private | Lower negative-recall precision than larger cloud models |
| Multi-prototype MiniLM classifier | Zero extra LLM call, `~0.1ms`–few ms CPU | Slightly weaker on novel jargon than fine-tuned classifiers |
| Single-flight RTX 4050 lock | Zero OOM / thread-safety bugs | Requests queue when GPU is busy and Groq is unavailable |
| In-memory recent traces window (`maxlen=50`) | Zero mandatory DB setup | Non-durable across restarts unless PostgreSQL is enabled |
| Opt-in `ADMIN_API_KEY` for DLQ | Frictionless local dev + protected prod | Must be explicitly configured before exposing gateway publicly |

## 8. Future Improvements
- Enable PostgreSQL (`POSTGRES_ENABLED=true` + `psycopg[binary]`) for durable historical analytics and audit queries.
- Connect OpenTelemetry `OTLP` exporter (`opentelemetry-exporter-otlp-proto-http`) to Jaeger/Tempo/Grafana Tempo.
- Bind `orchestrator_redis` to `./redis_data:/data` during a planned maintenance restart (migrating existing keys cleanly).
- Add automated Playwright browser tests for the four React console routes.
- Move authentication to signed JWT/OIDC tokens for multi-tenant deployments.
