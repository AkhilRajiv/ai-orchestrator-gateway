# ADR-005: Streaming Default Chat vs. Opt-In Structured JSON Mode

- **Status:** Approved (2026-12-23)
- **Scope:** Public API contract, inference pipeline, and output validation

## Context & Problem

The current gateway forces every local and cloud response through `{answer, intent_category, confidence_score, requires_action}` (`app/guardrail.py`, `app/router.py`). That breaks natural Server-Sent Events (SSE) token streaming, hurts code/markdown formatting, prevents OpenAI SDK compatibility, and conflates heuristic output checks with factual accuracy.

## Options Considered

1. **Keep forced JSON envelope for all requests**
2. **Remove structured JSON validation completely**
3. **Dual mode: standard streaming/free-form chat default + opt-in structured JSON mode behind OpenAI-compatible `/v1/chat/completions`**

## Decision

Adopt **Option 3**:
- **Primary inference API:** `POST /v1/chat/completions` and `GET /v1/models` (OpenAI-compatible request/response envelopes, standard `messages[]`, `stream`, `temperature`, `max_tokens`, `response_format`, `tools`, `usage`, and OpenAI-formatted error objects).
- **Default mode (free-form / SSE streaming):** Streams tokens directly as `text/event-stream` (`data: {...}\n\n` ending in `data: [DONE]\n\n`) when `stream=true`. Applies inbound guardrails, PII masking/policy enforcement, usage accounting, and client-disconnect cancellation — **no forced JSON wrapper**.
- **Opt-in structured mode (`response_format: {type: "json_object" | "json_schema", ...}`):** Preserves existing `OutputGuardrail` validation, fence stripping, schema checks, and single bounded retry loop (when provider supports it and request is non-streaming).
- **Legacy compatibility:** Keep `POST /api/v1/chat` as a thin authenticated wrapper mapping to structured mode during frontend migration, marked `deprecated` in OpenAPI.

## Rationale

Standard chat + streaming is essential for a usable modern AI product and SDK interoperability. Keeping structured JSON opt-in preserves the prototype's strongest validation logic where structured output is actually requested.

## Consequences & Trade-offs

- **Positive:** Real TTFT streaming, OpenAI SDK compatibility, accurate token metering, clean removal of the 1,000-character `{prompt}` cap (replaced by configurable token/byte limits).
- **Negative:** Two response paths to test; streaming requests cannot retroactively retry after first chunk is sent to the client.
- **Mitigation:** Normalize pre-first-token failures to trigger fallback seamlessly; emit an SSE error event and terminate cleanly on mid-stream failure.

## Reconsideration Conditions

Revisit adding OpenAI Responses API (`/v1/responses`) or Anthropic Messages compatibility once external client demand exists.
