# LLM Provider & Embedding Specification

**Status:** Phase 0B Baseline (implements ADR-003, ADR-004, ADR-005, ADR-006)  
**No permanent primary/fallback provider is selected yet.** Final selection happens via identical-workload benchmarking after Phase 3 builds the adapter contract.

---

## 1. `LLMProvider` Protocol Contract

```python
class ProviderErrorCode(str, Enum):
    AUTH_ERROR = "auth_error"                   # 401/403 — do NOT retry; trip alert
    RATE_LIMITED = "rate_limited"               # 429 — eligible for fallback (honor Retry-After)
    QUOTA_EXCEEDED = "quota_exceeded"           # billing/daily cap — fallback to next provider
    MODEL_NOT_FOUND = "model_not_found"         # 404 — mark model unavailable; fallback
    CONTEXT_LENGTH_EXCEEDED = "context_length"  # 400 — do NOT retry identically
    INVALID_REQUEST = "invalid_request"         # 400/422 — do NOT retry
    CONTENT_FILTERED = "content_filtered"       # safety block — return normalized refusal
    TIMEOUT = "timeout"                         # request/TTFT timeout — eligible for fallback
    PROVIDER_UNAVAILABLE = "unavailable"        # 5xx / connect error — count toward breaker
    CANCELLED = "cancelled"                     # client disconnected — do NOT fallback/retry
    INVALID_RESPONSE = "invalid_response"       # malformed JSON/SSE — bounded retry if pre-stream

@dataclass(frozen=True)
class ProviderCapabilities:
    supports_streaming: bool
    supports_json_object: bool
    supports_json_schema: bool
    supports_tool_calling: bool
    supports_tools_with_json_schema: bool
    supports_usage_in_stream: bool
    supports_reasoning_effort: bool
    supports_system_role: bool
    max_context_tokens: int
    max_output_tokens: int
    privacy_tier: Literal["local_private", "zdr_verified", "standard_no_train", "training_allowed"]

@dataclass(frozen=True)
class UsageMetrics:
    prompt_tokens: int
    completion_tokens: int
    cached_tokens: int
    total_tokens: int
    estimated: bool          # True if fallback tokenizer/char estimate was used
    estimated_cost_usd: Decimal | None

class LLMProvider(Protocol):
    provider_id: str
    async def generate(self, req: InferenceRequest) -> InferenceResponse: ...
    async def stream(self, req: InferenceRequest) -> AsyncIterator[StreamChunk]: ...
    async def health_check(self) -> ProviderHealth: ...
    async def list_models(self) -> list[ModelDescriptor]: ...
    def get_capabilities(self, model_id: str) -> ProviderCapabilities: ...
    def normalize_usage(self, raw_usage: dict | None, req: InferenceRequest, output_text: str) -> UsageMetrics: ...
    async def close(self) -> None: ...
```

### Handling Differences Across "OpenAI-Compatible" APIs

Even when every provider speaks `/v1/chat/completions`, real-world behavior differs. `OpenAICompatibleAdapter` encapsulates these via explicit per-provider capability flags — **core orchestration never branches on vendor name**:

| Dimension | Real-World Difference | Adapter Normalization Rule |
| :--- | :--- | :--- |
| **Streaming** | Some endpoints omit `usage` on final SSE chunk unless `stream_options: {"include_usage": true}` is sent; some reject `stream_options`. | Send `stream_options` only when `supports_usage_in_stream=True`; otherwise estimate tokens on completion and mark `tokens_estimated=True`. |
| **Tool calls** | Some models (e.g., Cerebras `gpt-oss-120b`) reject simultaneous `tools` + `response_format` JSON Schema; delta chunk formats vary. | Validate capability matrix pre-flight (`422` or route to capable model); normalize incremental `tool_calls` deltas into standard SSE chunks. |
| **Structured JSON** | Some providers support strict `json_schema` (`additionalProperties: false` required); others only support `json_object`; small local models require prompt instruction + retry. | Degrade `json_schema` → `json_object` + local Pydantic validation only when policy allows; otherwise filter out incapable providers during routing. |
| **Usage & Cost** | Token fields vary (`prompt_tokens_details.cached_tokens`, `thoughts_token_count` billed as output). | Always count reasoning/thinking tokens in `completion_tokens` when reported; compute `estimated_cost_usd` from configured rate table with fallback `None` (never silent `0.0`!). |
| **Errors & 429s** | Some return HTTP 200 with error JSON in SSE; `Retry-After` formats vary; Cerebras reserves default max output tokens upfront against TPM. | Always send explicit `max_tokens` / `max_completion_tokens`; parse SSE `error` frames into `ProviderError`; never trip circuit breaker on `INVALID_REQUEST` / `CONTEXT_LENGTH_EXCEEDED` / `CANCELLED`. |
| **Cancellation** | Client disconnect must abort upstream stream promptly to save tokens. | Wrap `httpx.AsyncClient.stream()` with task cancellation and explicit `await resp.aclose()` in `finally`. |
| **Roles** | Some endpoints normalize `system` ↔ `developer`; some require strictly alternating roles. | Map via `supports_system_role`; merge consecutive same-role messages inside adapter if required. |

---

## 2. `EmbeddingProvider` Protocol Contract

```python
class EmbeddingProvider(Protocol):
    provider_id: str
    model_id: str
    dimension: int
    async def embed_texts(self, texts: list[str]) -> list[list[float]]: ...
    async def health_check(self) -> ProviderHealth: ...
    async def close(self) -> None: ...
```

- **Modes:** `disabled` | `local_minilm` (optional `local-ml` extra, lazy-loaded) | `openai_compatible` (remote `/embeddings`).
- **Collection versioning (ADR-004):** Qdrant collection name = `{prefix}_{model_slug}_{dim}_v{schema_version}` (e.g., `aog_cache_minilm_l6_v2_384_v1`). Never write vectors from a different model/dimension into an existing collection.
- **No import-time downloads:** Zero model loading or network calls occur at module import.

---

## 3. Corrected Cloud Provider Shortlist & Comparison (Public Docs — Dec 2026)

> [!IMPORTANT]
> **Correction vs. Phase 0A:** Groq's official `console.groq.com/docs/rate-limits` lists **`10 RPM / 100 RPD`** (not `30 RPM / 1,000 RPD`) for Free Tier `openai/gpt-oss-20b` and `openai/gpt-oss-120b`. **All limits and pricing below are baseline documentation snapshots — account-specific console dashboards are authoritative.** Verify again immediately before running Phase 3 benchmarks.

### Initial Benchmark Shortlist

| Provider | Candidate Models | Tier Type | Pricing Baseline (per 1M tokens) | Official Free/Trial Limits Snapshot | Context / Max Output | OpenAI Base URL | Privacy / Data-Retention & Deprecation Notes |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Groq** *(active account in `.env`)* | `openai/gpt-oss-20b`, `openai/gpt-oss-120b` | **Permanent free tier** (no card) + paid Dev tier | `gpt-oss-20b`: ~\$0.075 in / \$0.30 out (cached input ~50% off); `gpt-oss-120b`: ~\$0.15 in / \$0.60 out *(verify in console)* | Free baseline (org-wide): **10 RPM, 100 RPD, 8K TPM, 200K TPD** *(cached tokens excluded from TPM/TPD)*. Dev tier up to 1K RPM / 250K TPM | 131,072 / 65,536 | `https://api.groq.com/openai/v1` | Production vs Preview lifecycle; older models (`llama-3.1-8b-instant`) moved to Enterprise/retired on free accounts. **Account console limits are authoritative.** |
| **Google Gemini API** *(register for benchmark)* | Active GA Flash / Flash-Lite / Pro tags *(confirm exact live IDs in AI Studio before benchmark)* | **Permanent free tier** (where eligible) + paid tier | Varies by generation & promo period (verify active SKU in AI Studio; paid tier excludes training) | Project-level dynamic RPM/TPM/RPD in AI Studio (**no guaranteed static free quota across all accounts**) | Typically 1M tokens | `https://generativelanguage.googleapis.com/v1beta/openai/` | **Important restrictions:** Free-tier eligibility is not guaranteed for all accounts/models. Free-tier traffic outside EEA/UK/CH may be used to improve Google products; apps serving end-users **in EEA/UK/CH must use paid tier** per Gemini API Terms. Never send unmasked PII on free tier. |
| **OpenRouter** *(register for benchmark)* | Selected `:free` models & paid ZDR models (`openrouter/free` for smoke tests only) | **Permanent free tier** (`:free`) + prepaid pass-through credits | Pass-through provider price (+ ~5.5% credit purchase fee) | Free `:free`: **20 RPM, 50 RPD** (<\$10 lifetime credits) → **20 RPM, 1,000 RPD** (≥\$10 lifetime credits); resets 00:00 UTC | Varies by routed model | `https://openrouter.ai/api/v1` | **Not safe for sensitive prod traffic on `:free` models:** many free hosts retain/train on prompts unless opted out. For private traffic, require **Verified ZDR** (`provider.zdr: true`) and opt out of training hosts. Check `GET /api/v1/endpoints/zdr`. |

### Deferred Watchlist (Post-Initial Benchmark)
- **Cerebras** (`gpt-oss-120b`, `qwen-3.8-27b`): **Temporary trial credit only** (\$5 / 30 days w/ payment method — **no permanent free tier**). Ultra-fast wafer-scale speeds; evaluate if paid latency tier is needed.
- **DeepSeek API** (`deepseek-flash`, `deepseek-v4-pro`): **Paid / minimal signup promo** (no permanent free tier). Very strong coding/cost ratio (50% off-peak pricing); evaluate data-residency suitability before production use.
- **Local / Optional Worker** (`Qwen2.5-1.5B-Instruct` already cached on `D:`, or **Ollama/vLLM**): **\$0 API cost**, hardware-bound, best `local_private` tier for sensitive/offline workloads.

---

## 4. Standardized Provider Benchmark Plan (Phase 3 Execution)

No external API calls occur during Phase 0B. In Phase 3, run **one repeatable CLI benchmark** through `OpenAICompatibleAdapter` across identical prompts:
- **60 prompts (6 × 10):** Technical debugging/architecture, code generation/refactoring (with automated syntax/test checks), multi-turn recall + negative-recall traps, strict JSON Schema extraction, ambiguous/underspecified prompts, safety/long-context (4K–8K tokens, respecting free-tier TPM!).
- **Recorded metrics:** JSON schema pass rate, code test pass rate, blinded technical quality rubric (1–5), streaming TTFT (p50/p95), end-to-end latency (p50/p95), tokens/sec, exact `prompt_tokens`/`completion_tokens`, HTTP 429/5xx/timeout rates, effective cost per 1,000 requests.
- **Selection rule:** Pick **1 Primary + 1 Fallback from different providers** (plus optional `local_private` worker) based on measured results and privacy policy — never hardcode a single vendor into core logic.

---

## 5. Graceful Degradation Matrix

| Unavailable Component | Behavior | HTTP / Routing Outcome |
| :--- | :--- | :--- |
| **Embedding provider (`disabled` or error)** | Skip Qdrant cache/RAG; fall back to rule/heuristic intent classifier | Requests still succeed normally (`cache_hit=false`) |
| **Qdrant down / timeout** | Bypass semantic cache lookup & async store; log metric | Live inference continues normally (`cache_status=degraded`) |
| **Local GPU worker offline** | Mark provider unhealthy; trip only its circuit breaker | `cloud_allowed` routes to healthy cloud providers; `local_only` fails closed (`503`) |
| **Single cloud provider 429/5xx/timeout** | Trip only that provider's breaker; fall back to next policy-eligible provider | Transparent failover before first streamed chunk; zero duplicate calls within one request |
| **Redis down** | Fail open **only** for cache/breaker read (prefer conservative healthy routing) with warning; **fail closed** for strict quota enforcement if `APP_ENV=production` | Configurable per env; Postgres remains authoritative for auth & conversations |
| **Celery broker down** | Return inference response; persist pending audit/DLQ directly or emit alert | Never lose user chat response; metric tracks enqueue failure |
| **PostgreSQL down** | `/health/ready` returns `503` | **Fail closed** for auth, conversations, and mutations (system of record) |
