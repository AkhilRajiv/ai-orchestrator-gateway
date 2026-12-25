import { useCallback, useEffect, useRef, useState } from "react";
import {
  AlertCircle,
  Loader2,
  MessageSquarePlus,
  RefreshCw,
  Send,
  Shield,
  Square,
  Zap,
} from "lucide-react";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { Separator } from "@/components/ui/separator";
import {
  fetchV1Models,
  sendChatCompletion,
  streamChatCompletion,
  type PrivacyMode,
  type V1ChatMessage,
  type V1GatewayMeta,
  type V1ModelItem,
  type V1Usage,
} from "@/lib/v1";

function newConversationId(): string {
  if (typeof crypto !== "undefined" && "randomUUID" in crypto) {
    return crypto.randomUUID();
  }
  return "00000000-0000-4000-8000-" + Date.now().toString(16).padStart(12, "0").slice(-12);
}

function fmtValue(val: number | string | null | undefined, suffix = ""): string {
  if (val === null || val === undefined) return "N/A";
  return `${val}${suffix}`;
}

export default function PlaygroundPage() {
  const [models, setModels] = useState<V1ModelItem[]>([]);
  const [modelsLoading, setModelsLoading] = useState(true);
  const [modelsError, setModelsError] = useState<string | null>(null);
  const [selectedModel, setSelectedModel] = useState<string>("");

  const [streamEnabled, setStreamEnabled] = useState(true);
  const [privacyMode, setPrivacyMode] = useState<PrivacyMode>("cloud_allowed");
  const [conversationId, setConversationId] = useState<string>(() => newConversationId());

  const [messages, setMessages] = useState<V1ChatMessage[]>([]);
  const [input, setInput] = useState("");
  const [sending, setSending] = useState(false);
  const [chatError, setChatError] = useState<string | null>(null);
  const [lastMeta, setLastMeta] = useState<V1GatewayMeta | null>(null);
  const [lastUsage, setLastUsage] = useState<V1Usage | null>(null);

  const abortRef = useRef<AbortController | null>(null);
  const endRef = useRef<HTMLDivElement>(null);

  const loadModels = useCallback(async () => {
    setModelsLoading(true);
    setModelsError(null);
    try {
      const list = await fetchV1Models();
      setModels(list);
      setSelectedModel((prev) =>
        prev && list.some((m) => m.id === prev) ? prev : (list[0]?.id ?? "")
      );
    } catch (err) {
      setModels([]);
      setModelsError(err instanceof Error ? err.message : "Failed to load models.");
    } finally {
      setModelsLoading(false);
    }
  }, []);

  useEffect(() => {
    let cancelled = false;
    const run = async () => {
      try {
        const list = await fetchV1Models();
        if (cancelled) return;
        setModels(list);
        setModelsError(null);
        setSelectedModel((prev) =>
          prev && list.some((m) => m.id === prev) ? prev : (list[0]?.id ?? "")
        );
      } catch (err) {
        if (cancelled) return;
        setModels([]);
        setModelsError(err instanceof Error ? err.message : "Failed to load models.");
      } finally {
        if (!cancelled) setModelsLoading(false);
      }
    };
    void run();
    return () => {
      cancelled = true;
    };
  }, []);

  useEffect(() => {
    endRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages, sending]);

  useEffect(() => {
    return () => {
      abortRef.current?.abort();
    };
  }, []);

  const handleStop = () => {
    abortRef.current?.abort();
    abortRef.current = null;
    setSending(false);
  };

  const handleNewConversation = () => {
    handleStop();
    setMessages([]);
    setLastMeta(null);
    setLastUsage(null);
    setChatError(null);
    setConversationId(newConversationId());
  };

  const handleSend = async () => {
    const prompt = input.trim();
    if (!prompt || sending) return;

    setInput("");
    setChatError(null);
    setLastMeta(null);
    setLastUsage(null);

    const history: V1ChatMessage[] = [...messages, { role: "user", content: prompt }];
    setMessages(history);
    setSending(true);

    const controller = new AbortController();
    abortRef.current = controller;

    const reqPayload = {
      model: selectedModel || undefined,
      messages: history,
      privacy_mode: privacyMode,
      conversation_id: conversationId,
      store: privacyMode === "cloud_allowed",
    };

    try {
      if (streamEnabled) {
        let assistantText = "";
        setMessages((prev) => [...prev, { role: "assistant", content: "" }]);
        await streamChatCompletion(reqPayload, {
          signal: controller.signal,
          onDelta: (delta) => {
            assistantText += delta;
            setMessages((prev) => {
              const copy = prev.slice();
              const lastIdx = copy.length - 1;
              if (lastIdx >= 0 && copy[lastIdx].role === "assistant") {
                copy[lastIdx] = { role: "assistant", content: assistantText };
              }
              return copy;
            });
          },
          onMeta: (meta, usage) => {
            if (meta) setLastMeta(meta);
            if (usage !== undefined) setLastUsage(usage ?? null);
          },
          onDone: () => {
            setSending(false);
            abortRef.current = null;
          },
          onError: (msg, code) => {
            setSending(false);
            abortRef.current = null;
            setChatError(code ? `${msg} (${code})` : msg);
            if (!assistantText) {
              setMessages((prev) =>
                prev.length > 0 && prev[prev.length - 1].role === "assistant" && !prev[prev.length - 1].content
                  ? prev.slice(0, -1)
                  : prev
              );
            }
          },
        });
      } else {
        const resp = await sendChatCompletion(reqPayload, controller.signal);
        const reply = resp.choices[0]?.message?.content ?? "";
        setMessages((prev) => [...prev, { role: "assistant", content: reply }]);
        setLastMeta(resp.x_gateway ?? null);
        setLastUsage(resp.usage ?? null);
      }
    } catch (err) {
      if (err instanceof Error && err.name === "AbortError") {
        setChatError("Request cancelled by user.");
      } else {
        setChatError(err instanceof Error ? err.message : "Completion request failed.");
      }
    } finally {
      setSending(false);
      abortRef.current = null;
    }
  };

  const activeModelObj = models.find((m) => m.id === selectedModel);

  return (
    <div className="flex h-full w-full flex-col gap-4 overflow-auto bg-zinc-950 p-4 text-zinc-100 md:p-6">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h2 className="text-2xl font-bold tracking-tight">AI Gateway Playground</h2>
          <p className="mt-0.5 text-sm text-zinc-500">
            Authenticated OpenAI-compatible inference via <code className="text-zinc-300">/v1/chat/completions</code>.
          </p>
        </div>
        <div className="flex flex-wrap items-center gap-2">
          <Button variant="outline" size="sm" onClick={() => void loadModels()} disabled={modelsLoading}>
            <RefreshCw className={`mr-1.5 h-3.5 w-3.5 ${modelsLoading ? "animate-spin" : ""}`} />
            Models
          </Button>
          <Button variant="outline" size="sm" onClick={handleNewConversation}>
            <MessageSquarePlus className="mr-1.5 h-3.5 w-3.5" />
            New Chat
          </Button>
        </div>
      </div>

      <div className="grid flex-1 grid-cols-1 gap-4 lg:grid-cols-12 min-h-0">
        {/* Main Chat Panel */}
        <Card className="flex flex-col border-zinc-800 bg-zinc-900/50 lg:col-span-8 min-h-[420px]">
          <CardHeader className="flex flex-row flex-wrap items-center justify-between gap-3 border-b border-zinc-800/80 pb-3">
            <div className="flex flex-wrap items-center gap-2">
              <label htmlFor="playground-model" className="text-xs text-zinc-400">
                Model
              </label>
              <select
                id="playground-model"
                value={selectedModel}
                onChange={(e) => setSelectedModel(e.target.value)}
                disabled={modelsLoading || models.length === 0}
                className="rounded-md border border-zinc-700 bg-zinc-950 px-2.5 py-1.5 text-xs text-zinc-100 focus:outline-none focus:ring-1 focus:ring-zinc-500"
              >
                {models.length === 0 ? (
                  <option value="">{modelsLoading ? "Loading..." : "No models available"}</option>
                ) : (
                  models.map((m) => (
                    <option key={`${m.owned_by}:${m.id}`} value={m.id}>
                      {m.id} ({m.owned_by})
                    </option>
                  ))
                )}
              </select>

              <label htmlFor="playground-privacy" className="ml-1 text-xs text-zinc-400">
                Privacy
              </label>
              <select
                id="playground-privacy"
                value={privacyMode}
                onChange={(e) => setPrivacyMode(e.target.value as PrivacyMode)}
                className="rounded-md border border-zinc-700 bg-zinc-950 px-2.5 py-1.5 text-xs text-zinc-100 focus:outline-none focus:ring-1 focus:ring-zinc-500"
              >
                <option value="cloud_allowed">cloud_allowed</option>
                <option value="no_cache">no_cache</option>
                <option value="local_only">local_only</option>
              </select>
            </div>

            <label className="flex cursor-pointer items-center gap-1.5 text-xs text-zinc-300">
              <input
                type="checkbox"
                checked={streamEnabled}
                onChange={(e) => setStreamEnabled(e.target.checked)}
                className="accent-emerald-500"
              />
              Stream SSE
            </label>
          </CardHeader>

          <CardContent className="flex flex-1 flex-col gap-3 overflow-hidden p-4 min-h-0">
            {modelsError && (
              <div
                role="alert"
                className="flex items-center gap-2 rounded-md border border-amber-500/30 bg-amber-500/10 px-3 py-2 text-xs text-amber-300"
              >
                <AlertCircle className="h-4 w-4 shrink-0" />
                <span>Unable to load models: {modelsError}</span>
              </div>
            )}

            <div className="flex-1 space-y-3 overflow-y-auto pr-1 min-h-[240px]">
              {messages.length === 0 ? (
                <div className="flex h-full flex-col items-center justify-center gap-2 text-center text-sm text-zinc-500">
                  <Zap className="h-6 w-6 text-zinc-600" />
                  <p>Send a message to invoke the gateway pipeline.</p>
                  <p className="text-xs text-zinc-600">
                    Messages are held in memory only for this tab session.
                  </p>
                </div>
              ) : (
                messages.map((msg, idx) => (
                  <div
                    key={idx}
                    className={`flex ${msg.role === "user" ? "justify-end" : "justify-start"}`}
                  >
                    <div
                      className={`max-w-[85%] whitespace-pre-wrap rounded-lg px-3.5 py-2.5 text-sm leading-relaxed ${
                        msg.role === "user"
                          ? "bg-emerald-900/40 border border-emerald-700/40 text-emerald-50"
                          : "bg-zinc-950 border border-zinc-800 text-zinc-200"
                      }`}
                    >
                      {msg.content || (sending ? "..." : "")}
                    </div>
                  </div>
                ))
              )}
              <div ref={endRef} />
            </div>

            {chatError && (
              <div
                role="alert"
                className="flex items-center gap-2 rounded-md border border-rose-500/30 bg-rose-500/10 px-3 py-2 text-xs text-rose-300"
              >
                <AlertCircle className="h-4 w-4 shrink-0" />
                <span>{chatError}</span>
              </div>
            )}

            <div className="flex gap-2 pt-1">
              <Input
                aria-label="Prompt message"
                value={input}
                onChange={(e) => setInput(e.target.value)}
                onKeyDown={(e) => {
                  if (e.key === "Enter" && !e.shiftKey) {
                    e.preventDefault();
                    void handleSend();
                  }
                }}
                placeholder="Ask a question through /v1/chat/completions..."
                disabled={sending}
                className="border-zinc-700 bg-zinc-950 text-zinc-100"
              />
              {sending ? (
                <Button type="button" variant="outline" onClick={handleStop} aria-label="Stop stream">
                  <Square className="mr-1.5 h-3.5 w-3.5 fill-rose-400 text-rose-400" />
                  Stop
                </Button>
              ) : (
                <Button
                  type="button"
                  onClick={() => void handleSend()}
                  disabled={!input.trim()}
                  aria-label="Send message"
                >
                  <Send className="mr-1.5 h-3.5 w-3.5" />
                  Send
                </Button>
              )}
            </div>
          </CardContent>
        </Card>

        {/* Metadata & Usage Panel */}
        <Card className="border-zinc-800 bg-zinc-900/50 lg:col-span-4">
          <CardHeader className="border-b border-zinc-800/80 pb-3">
            <CardTitle className="flex items-center gap-2 text-sm">
              <Shield className="h-4 w-4 text-emerald-400" />
              Response Metadata &amp; Usage
            </CardTitle>
          </CardHeader>
          <CardContent className="space-y-4 pt-4 text-xs">
            <div className="space-y-2">
              <div className="flex justify-between">
                <span className="text-zinc-500">Status</span>
                <span className="flex items-center gap-1.5 text-zinc-200">
                  {sending && <Loader2 className="h-3 w-3 animate-spin text-emerald-400" />}
                  {sending ? (streamEnabled ? "Streaming..." : "Waiting...") : "Idle"}
                </span>
              </div>
              <div className="flex justify-between">
                <span className="text-zinc-500">Privacy Tier</span>
                <span className="text-zinc-200">
                  {activeModelObj?.x_gateway?.privacy_tier ?? "N/A"}
                </span>
              </div>
              <div className="flex justify-between">
                <span className="text-zinc-500">Provider</span>
                <span className="text-zinc-200">{fmtValue(lastMeta?.provider)}</span>
              </div>
              <div className="flex justify-between">
                <span className="text-zinc-500">Model Used</span>
                <span className="truncate max-w-[180px] text-zinc-200">
                  {fmtValue(lastMeta?.model)}
                </span>
              </div>
              <div className="flex justify-between">
                <span className="text-zinc-500">Route Reason</span>
                <span className="text-zinc-200">{fmtValue(lastMeta?.route_reason)}</span>
              </div>
              <div className="flex justify-between items-center">
                <span className="text-zinc-500">Cache Hit</span>
                {lastMeta?.cache_hit === undefined ? (
                  <span className="text-zinc-400">N/A</span>
                ) : (
                  <Badge
                    variant="outline"
                    className={
                      lastMeta.cache_hit
                        ? "border-emerald-500/30 bg-emerald-500/10 text-emerald-300 text-[10px]"
                        : "border-zinc-700 text-zinc-400 text-[10px]"
                    }
                  >
                    {lastMeta.cache_hit ? "HIT" : "MISS"}
                  </Badge>
                )}
              </div>
              <div className="flex justify-between">
                <span className="text-zinc-500">PII Detected</span>
                <span className="text-zinc-200">
                  {lastMeta?.pii_detected === undefined
                    ? "N/A"
                    : lastMeta.pii_detected
                      ? `Yes (${(lastMeta.pii_types || []).join(", ")})`
                      : "No"}
                </span>
              </div>
              <div className="flex justify-between">
                <span className="text-zinc-500">Latency</span>
                <span className="text-zinc-200">{fmtValue(lastMeta?.latency_ms, " ms")}</span>
              </div>
              <div className="flex justify-between">
                <span className="text-zinc-500">TTFT</span>
                <span className="text-zinc-200">{fmtValue(lastMeta?.ttft_ms, " ms")}</span>
              </div>
            </div>

            <Separator className="bg-zinc-800" />

            <div className="space-y-2">
              <p className="font-medium text-zinc-300">Token Usage &amp; Cost</p>
              <div className="flex justify-between">
                <span className="text-zinc-500">Prompt Tokens</span>
                <span className="text-zinc-200">{fmtValue(lastUsage?.prompt_tokens)}</span>
              </div>
              <div className="flex justify-between">
                <span className="text-zinc-500">Completion Tokens</span>
                <span className="text-zinc-200">{fmtValue(lastUsage?.completion_tokens)}</span>
              </div>
              <div className="flex justify-between">
                <span className="text-zinc-500">Total Tokens</span>
                <span className="text-zinc-200">{fmtValue(lastUsage?.total_tokens)}</span>
              </div>
              <div className="flex justify-between">
                <span className="text-zinc-500">Usage Source</span>
                <span className="text-zinc-200">
                  {lastUsage === null ? "N/A" : lastUsage.estimated ? "Estimated" : "Reported"}
                </span>
              </div>
              <div className="flex justify-between">
                <span className="text-zinc-500">Estimated Cost (USD)</span>
                <span className="text-zinc-200">
                  {lastUsage?.estimated_cost_usd !== null &&
                  lastUsage?.estimated_cost_usd !== undefined
                    ? `$${lastUsage.estimated_cost_usd}`
                    : "N/A"}
                </span>
              </div>
            </div>

            {lastMeta?.trace_id && (
              <>
                <Separator className="bg-zinc-800" />
                <div className="space-y-1">
                  <span className="text-zinc-500">Trace ID</span>
                  <p className="break-all font-mono text-[10px] text-zinc-400">
                    {lastMeta.trace_id}
                  </p>
                </div>
              </>
            )}
          </CardContent>
        </Card>
      </div>
    </div>
  );
}
