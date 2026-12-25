import { authFetch, parseApiError } from "@/lib/auth";

export interface V1ModelItem {
  id: string;
  object: "model";
  created: number;
  owned_by: string;
  x_gateway?: {
    provider_id: string;
    display_name: string;
    privacy_tier: string;
    supports_streaming: boolean;
    supports_json_object: boolean;
    supports_json_schema: boolean;
    supports_tool_calling: boolean;
  };
}

export interface V1Usage {
  prompt_tokens: number;
  completion_tokens: number;
  cached_tokens?: number;
  total_tokens: number;
  estimated?: boolean;
  estimated_cost_usd?: number | null;
}

export interface V1GatewayMeta {
  request_id?: string;
  trace_id?: string;
  provider?: string;
  model?: string;
  route_reason?: string;
  cache_hit?: boolean;
  cache_score?: number;
  pii_detected?: boolean;
  pii_types?: string[];
  privacy_mode?: string;
  latency_ms?: number;
  ttft_ms?: number | null;
}

export interface V1ChatMessage {
  role: "system" | "user" | "assistant";
  content: string;
}

export type PrivacyMode = "cloud_allowed" | "no_cache" | "local_only";

export interface V1ChatCompletionRequest {
  model?: string;
  messages: V1ChatMessage[];
  stream?: boolean;
  temperature?: number;
  max_tokens?: number;
  conversation_id?: string;
  privacy_mode?: PrivacyMode;
  store?: boolean;
}

export interface V1ChatCompletionResponse {
  id: string;
  object: "chat.completion";
  created: number;
  model: string;
  choices: Array<{
    index: number;
    message: { role: "assistant"; content: string };
    finish_reason: string | null;
  }>;
  usage: V1Usage | null;
  x_gateway?: V1GatewayMeta;
}

export interface ParsedSseEvent {
  type: "chunk" | "done" | "error";
  contentDelta?: string;
  finishReason?: string | null;
  usage?: V1Usage | null;
  gatewayMeta?: V1GatewayMeta;
  errorMessage?: string;
  errorCode?: string;
}

export function parseSseFrame(rawLine: string): ParsedSseEvent | null {
  const line = rawLine.trim();
  if (!line || line.startsWith(":") || !line.startsWith("data:")) {
    return null;
  }
  const payload = line.slice(5).trim();
  if (!payload) return null;
  if (payload === "[DONE]") {
    return { type: "done" };
  }
  let parsed: Record<string, unknown>;
  try {
    parsed = JSON.parse(payload) as Record<string, unknown>;
  } catch {
    return {
      type: "error",
      errorMessage: "Received malformed SSE payload from gateway.",
      errorCode: "invalid_sse",
    };
  }
  if (parsed.error && typeof parsed.error === "object") {
    const errObj = parsed.error as { message?: string; code?: string };
    return {
      type: "error",
      errorMessage: errObj.message || "Streaming request failed.",
      errorCode: errObj.code,
    };
  }
  const choices = Array.isArray(parsed.choices) ? parsed.choices : [];
  const first = choices[0] as
    | { delta?: { content?: string }; finish_reason?: string | null }
    | undefined;
  return {
    type: "chunk",
    contentDelta: typeof first?.delta?.content === "string" ? first.delta.content : "",
    finishReason: first?.finish_reason ?? null,
    usage: (parsed.usage as V1Usage | undefined) ?? undefined,
    gatewayMeta: (parsed.x_gateway as V1GatewayMeta | undefined) ?? undefined,
  };
}

export async function fetchV1Models(): Promise<V1ModelItem[]> {
  const resp = await authFetch("/v1/models");
  if (!resp.ok) {
    throw await parseApiError(resp);
  }
  const body = (await resp.json()) as { object?: string; data?: V1ModelItem[] };
  return Array.isArray(body.data) ? body.data : [];
}

export async function sendChatCompletion(
  payload: V1ChatCompletionRequest,
  signal?: AbortSignal
): Promise<V1ChatCompletionResponse> {
  const resp = await authFetch("/v1/chat/completions", {
    method: "POST",
    body: JSON.stringify({ ...payload, stream: false }),
    signal,
  });
  if (!resp.ok) {
    throw await parseApiError(resp);
  }
  return (await resp.json()) as V1ChatCompletionResponse;
}

export async function streamChatCompletion(
  payload: V1ChatCompletionRequest,
  handlers: {
    signal?: AbortSignal;
    onDelta: (text: string) => void;
    onMeta?: (meta: V1GatewayMeta | undefined, usage: V1Usage | null | undefined) => void;
    onDone: () => void;
    onError: (message: string, code?: string) => void;
  }
): Promise<void> {
  let resp: Response;
  try {
    resp = await authFetch("/v1/chat/completions", {
      method: "POST",
      body: JSON.stringify({ ...payload, stream: true }),
      signal: handlers.signal,
    });
  } catch (err) {
    if (err instanceof Error && err.name === "AbortError") {
      handlers.onError("Stream cancelled by user.", "cancelled");
      return;
    }
    handlers.onError(err instanceof Error ? err.message : "Network error.");
    return;
  }

  if (!resp.ok) {
    const apiErr = await parseApiError(resp);
    handlers.onError(apiErr.message, apiErr.code);
    return;
  }

  if (!resp.body) {
    handlers.onError("Gateway returned an empty stream body.", "empty_stream");
    return;
  }

  const reader = resp.body.getReader();
  const decoder = new TextDecoder("utf-8");
  let buffer = "";
  let sawDone = false;

  try {
    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });
      const parts = buffer.split(/\r?\n/);
      buffer = parts.pop() ?? "";
      for (const line of parts) {
        const evt = parseSseFrame(line);
        if (!evt) continue;
        if (evt.type === "done") {
          sawDone = true;
          handlers.onDone();
          return;
        }
        if (evt.type === "error") {
          handlers.onError(evt.errorMessage || "Streaming error.", evt.errorCode);
          return;
        }
        if (evt.contentDelta) {
          handlers.onDelta(evt.contentDelta);
        }
        if (evt.gatewayMeta || evt.usage !== undefined) {
          handlers.onMeta?.(evt.gatewayMeta, evt.usage ?? null);
        }
      }
    }

    if (buffer.trim()) {
      const evt = parseSseFrame(buffer);
      if (evt?.type === "done") {
        sawDone = true;
        handlers.onDone();
        return;
      }
      if (evt?.type === "error") {
        handlers.onError(evt.errorMessage || "Streaming error.", evt.errorCode);
        return;
      }
      if (evt?.contentDelta) {
        handlers.onDelta(evt.contentDelta);
      }
      if (evt?.gatewayMeta || evt?.usage !== undefined) {
        handlers.onMeta?.(evt.gatewayMeta, evt.usage ?? null);
      }
    }

    if (!sawDone) {
      handlers.onError(
        "Stream ended unexpectedly before completion ([DONE] missing).",
        "incomplete_stream"
      );
    }
  } catch (err) {
    if (err instanceof Error && err.name === "AbortError") {
      handlers.onError("Stream cancelled by user.", "cancelled");
      return;
    }
    handlers.onError(
      err instanceof Error ? err.message : "Stream interrupted.",
      "stream_interrupted"
    );
  } finally {
    try {
      await reader.cancel();
    } catch {
      // ignore cancel errors on already-closed reader
    }
  }
}
