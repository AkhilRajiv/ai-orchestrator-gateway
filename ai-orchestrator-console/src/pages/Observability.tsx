import { useCallback, useEffect, useState } from "react";
import {
  Activity,
  Cpu,
  Database,
  ShieldAlert,
  Zap,
  Server,
  RefreshCcw,
  Pause,
  Play,
  AlertTriangle,
} from "lucide-react";
import { Card, CardHeader, CardTitle, CardContent } from "@/components/ui/card";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import {
  fetchObservabilitySummary,
  type ObservabilitySummary,
} from "@/lib/api";

const STATUS_BADGE_CLASS = (status: string): string => {
  const s = status.toLowerCase();
  if (
    [
      "operational",
      "online",
      "connected",
      "ready",
      "healthy",
      "closed",
      "otlp_exporter_active",
      "console_exporter_active",
    ].includes(s)
  ) {
    return "bg-emerald-500/10 text-emerald-400 border-emerald-500/20";
  }
  if (
    [
      "configured",
      "configured_unverified",
      "unconfigured",
      "local_sdk_no_exporter",
      "half-open",
      "disabled",
    ].includes(s)
  ) {
    return "bg-amber-500/10 text-amber-400 border-amber-500/20";
  }
  return "bg-rose-500/10 text-rose-400 border-rose-500/20";
};

const LABEL_MAP: Record<string, string> = {
  fastapi_gateway: "FastAPI Gateway",
  redis: "Redis Store",
  qdrant: "Qdrant Vector DB",
  local_inference: "Local Inference (Qwen)",
  groq_cloud: "Groq Cloud API",
  prometheus: "Prometheus Server",
  postgres: "PostgreSQL Audit DB",
  opentelemetry: "OpenTelemetry Tracing",
};

const ROUTE_GROUP_LABELS: Record<string, { label: string; bar: string }> = {
  local_gpu: { label: "Local GPU (RTX)", bar: "bg-purple-500" },
  groq_cloud: { label: "Groq Cloud", bar: "bg-blue-500" },
  semantic_cache: { label: "Semantic Cache", bar: "bg-emerald-500" },
  guardrail: { label: "Guardrail Blocked", bar: "bg-rose-500" },
  fallback: { label: "Fallback", bar: "bg-amber-500" },
};

export default function Observability() {
  const [summary, setSummary] = useState<ObservabilitySummary | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [autoRefresh, setAutoRefresh] = useState(true);
  const [lastUpdated, setLastUpdated] = useState<string | null>(null);

  const loadSummary = useCallback(async () => {
    try {
      const data = await fetchObservabilitySummary();
      setSummary(data);
      setError(null);
      setLastUpdated(new Date().toLocaleTimeString());
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to load observability summary.");
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    let cancelled = false;
    const run = async () => {
      try {
        const data = await fetchObservabilitySummary();
        if (cancelled) return;
        setSummary(data);
        setError(null);
        setLastUpdated(new Date().toLocaleTimeString());
      } catch (err) {
        if (cancelled) return;
        setError(err instanceof Error ? err.message : "Failed to load observability summary.");
      } finally {
        if (!cancelled) setLoading(false);
      }
    };
    void run();
    if (!autoRefresh) {
      return () => {
        cancelled = true;
      };
    }
    const id = window.setInterval(() => {
      void run();
    }, 5000);
    return () => {
      cancelled = true;
      window.clearInterval(id);
    };
  }, [autoRefresh]);

  const totalRouting = summary
    ? Object.values(summary.routing.by_group).reduce((acc, n) => acc + n, 0)
    : 0;

  return (
    <div className="flex flex-col h-full w-full bg-zinc-950 p-6 overflow-auto text-zinc-100 font-sans gap-6">
      {/* Header Section */}
      <div className="flex flex-wrap justify-between items-center gap-4 pb-2">
        <div>
          <h2 className="text-2xl font-bold tracking-tight text-zinc-100">System Observability</h2>
          <p className="text-sm text-zinc-500 mt-1">
            Live snapshot from FastAPI Prometheus registry
            {lastUpdated ? ` • Updated ${lastUpdated}` : ""}
          </p>
        </div>
        <div className="flex items-center gap-3">
          {summary && (
            <Badge variant="outline" className={STATUS_BADGE_CLASS(summary.overall_status)}>
              {summary.overall_status.toUpperCase()}
            </Badge>
          )}
          <Button
            variant="outline"
            size="sm"
            onClick={() => setAutoRefresh((v) => !v)}
            className="bg-zinc-900/50 border-zinc-800 text-zinc-300 hover:bg-zinc-800"
          >
            {autoRefresh ? <Pause className="h-3.5 w-3.5 mr-1.5" /> : <Play className="h-3.5 w-3.5 mr-1.5" />}
            {autoRefresh ? "Pause" : "Resume"}
          </Button>
          <Button
            variant="outline"
            size="sm"
            onClick={() => void loadSummary()}
            className="bg-zinc-900/50 border-zinc-800 text-zinc-300 hover:bg-zinc-800"
          >
            <RefreshCcw className={`h-3.5 w-3.5 mr-1.5 ${loading ? "animate-spin" : ""}`} />
            Refresh
          </Button>
        </div>
      </div>

      {/* Error State */}
      {error && (
        <div className="flex items-center gap-3 rounded-lg border border-rose-500/30 bg-rose-500/10 px-4 py-3 text-sm text-rose-300">
          <AlertTriangle className="h-4 w-4 shrink-0" />
          <span>Unable to reach observability API: {error}. Verify FastAPI backend is running.</span>
        </div>
      )}

      {/* Initial Loading State */}
      {loading && !summary && (
        <Card className="border-zinc-800 bg-zinc-900/50 p-8 text-center text-sm text-zinc-400">
          Loading live metrics from backend...
        </Card>
      )}

      {summary && (
        <>
          {/* Top Row: Core Metrics */}
          <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-4 gap-4">
            {/* Metric 1: Requests & Throughput */}
            <Card className="border-zinc-800 bg-zinc-900/50 shadow-lg">
              <CardHeader className="flex flex-row items-center justify-between pb-2">
                <CardTitle className="text-sm font-medium text-zinc-400">Requests Processed</CardTitle>
                <Zap className="h-4 w-4 text-emerald-400" />
              </CardHeader>
              <CardContent>
                <div className="text-2xl font-bold text-zinc-100">
                  {summary.requests.total}
                  <span className="text-sm text-zinc-500 font-normal ml-2">
                    ({summary.requests.avg_throughput_rps.toFixed(3)} req/s)
                  </span>
                </div>
                <p className="text-xs text-zinc-500 mt-2">
                  {summary.requests.successful} ok • {summary.requests.blocked} blocked • {summary.requests.failed} failed
                </p>
              </CardContent>
            </Card>

            {/* Metric 2: Vector Cache */}
            <Card className="border-zinc-800 bg-zinc-900/50 shadow-lg">
              <CardHeader className="flex flex-row items-center justify-between pb-2">
                <CardTitle className="text-sm font-medium text-zinc-400">Qdrant Cache Hit Rate</CardTitle>
                <Database className="h-4 w-4 text-amber-400" />
              </CardHeader>
              <CardContent>
                <div className="text-2xl font-bold text-zinc-100">
                  {(summary.cache.hit_ratio * 100).toFixed(1)}%
                </div>
                <div className="mt-3 h-1.5 w-full bg-zinc-800 rounded-full overflow-hidden">
                  <div
                    className="h-full bg-amber-500 transition-all"
                    style={{ width: `${Math.min(100, summary.cache.hit_ratio * 100)}%` }}
                  />
                </div>
                <p className="text-xs text-zinc-500 mt-2">
                  {summary.cache.hits} hits • {summary.cache.misses} misses • {summary.cache.rag_near_misses} RAG • {summary.cache.bypassed_pii} PII bypass • {summary.cache.bypassed_followup ?? 0} follow-up bypass
                </p>
              </CardContent>
            </Card>

            {/* Metric 3: Latency */}
            <Card className="border-zinc-800 bg-zinc-900/50 shadow-lg">
              <CardHeader className="flex flex-row items-center justify-between pb-2">
                <CardTitle className="text-sm font-medium text-zinc-400">Gateway Latency</CardTitle>
                <Activity className="h-4 w-4 text-blue-400" />
              </CardHeader>
              <CardContent>
                <div className="text-2xl font-bold text-zinc-100">
                  {summary.latency.avg_ms.toFixed(1)}{" "}
                  <span className="text-sm text-zinc-500 font-normal">ms avg</span>
                </div>
                <p className="text-xs text-zinc-500 mt-2">
                  Recent avg: {summary.latency.recent_avg_ms.toFixed(1)} ms • Samples: {summary.latency.sample_count}
                </p>
              </CardContent>
            </Card>

            {/* Metric 4: GPU & DLQ */}
            <Card className="border-zinc-800 bg-zinc-900/50 shadow-lg">
              <CardHeader className="flex flex-row items-center justify-between pb-2">
                <CardTitle className="text-sm font-medium text-zinc-400">GPU & DLQ Status</CardTitle>
                <Cpu className="h-4 w-4 text-purple-400" />
              </CardHeader>
              <CardContent>
                <div className="text-2xl font-bold text-zinc-100 flex items-center gap-2">
                  <span>{summary.gpu.saturated ? "Busy" : "Idle"}</span>
                  <Badge variant="outline" className={STATUS_BADGE_CLASS(summary.circuit_breaker.state)}>
                    CB: {summary.circuit_breaker.state}
                  </Badge>
                </div>
                <p className="text-xs text-zinc-500 mt-2">
                  Active: {summary.gpu.active_tasks} • Queued: {summary.gpu.queued_requests} • DLQ: {summary.dlq_size}
                </p>
              </CardContent>
            </Card>
          </div>

          {/* Middle Row: Routing Distribution & Node Health */}
          <div className="grid grid-cols-1 lg:grid-cols-3 gap-4">
            {/* Routing Distribution */}
            <Card className="col-span-1 border-zinc-800 bg-zinc-900/50 shadow-lg">
              <CardHeader className="pb-4 border-b border-zinc-800/80">
                <CardTitle className="text-sm font-semibold flex items-center gap-2">
                  <ShieldAlert className="h-4 w-4 text-purple-400" />
                  Routing Distribution
                </CardTitle>
              </CardHeader>
              <CardContent className="pt-4 space-y-3">
                {totalRouting === 0 ? (
                  <p className="text-xs text-zinc-500">No chat requests recorded since process start.</p>
                ) : (
                  Object.entries(summary.routing.by_group).map(([key, count]) => {
                    const meta = ROUTE_GROUP_LABELS[key] ?? { label: key, bar: "bg-zinc-500" };
                    const pct = totalRouting > 0 ? (count / totalRouting) * 100 : 0;
                    return (
                      <div key={key} className="space-y-1">
                        <div className="flex justify-between text-xs">
                          <span className="text-zinc-300">{meta.label}</span>
                          <span className="text-zinc-500">
                            {count} ({pct.toFixed(0)}%)
                          </span>
                        </div>
                        <div className="h-1.5 w-full bg-zinc-800 rounded-full overflow-hidden">
                          <div className={`h-full ${meta.bar}`} style={{ width: `${pct}%` }} />
                        </div>
                      </div>
                    );
                  })
                )}
              </CardContent>
            </Card>

            {/* Dependency Health Matrix */}
            <Card className="col-span-1 lg:col-span-2 border-zinc-800 bg-zinc-900/50 shadow-lg">
              <CardHeader className="pb-4 border-b border-zinc-800/80">
                <CardTitle className="text-sm font-semibold flex items-center gap-2">
                  <Server className="h-4 w-4 text-zinc-400" />
                  Dependency Health Matrix
                </CardTitle>
              </CardHeader>
              <CardContent className="pt-4 grid grid-cols-1 md:grid-cols-2 gap-3">
                {Object.entries(summary.dependencies).map(([key, dep]) => (
                  <div
                    key={key}
                    className="flex items-start justify-between gap-2 rounded-md border border-zinc-800/70 bg-zinc-950/50 px-3 py-2.5"
                  >
                    <div className="min-w-0">
                      <div className="text-sm text-zinc-200">{LABEL_MAP[key] ?? key}</div>
                      {dep.detail && (
                        <p className="text-[11px] text-zinc-500 break-words leading-snug mt-0.5">
                          {dep.detail}
                        </p>
                      )}
                      {dep.device && (
                        <p className="text-[11px] text-zinc-500 mt-0.5">
                          {dep.device.toUpperCase()} • {dep.busy ? "busy" : "idle"}
                        </p>
                      )}
                      {dep.circuit_breaker_state && (
                        <p className="text-[11px] text-zinc-500 mt-0.5 break-words">
                          Model: {dep.model} • Status: {dep.model_status ?? dep.status} • CB: {dep.circuit_breaker_state} (tracks failures only)
                        </p>
                      )}
                    </div>
                    <Badge variant="outline" className={`shrink-0 text-[10px] ${STATUS_BADGE_CLASS(dep.status)}`}>
                      {dep.status}
                    </Badge>
                  </div>
                ))}
              </CardContent>
            </Card>
          </div>

          {/* Bottom Row: Recent Non-PII Traces */}
          <Card className="border-zinc-800 bg-zinc-900/50 shadow-lg">
            <CardHeader className="pb-4 border-b border-zinc-800/80 flex flex-row justify-between items-center">
              <CardTitle className="text-sm font-semibold flex items-center gap-2">
                <Zap className="h-4 w-4 text-amber-400" />
                Recent Gateway Traces (Non-PII Metadata)
              </CardTitle>
              <Badge variant="outline" className="text-[10px] text-zinc-400 border-zinc-700">
                {summary.durable_history_enabled ? "PostgreSQL + Memory" : "In-Memory Process Window"}
              </Badge>
            </CardHeader>
            <CardContent className="pt-0 px-0 overflow-hidden">
              {summary.recent_traces.length === 0 ? (
                <div className="p-6 text-center text-sm text-zinc-500">
                  No requests recorded yet. Send a prompt in Command Center to populate live traces.
                </div>
              ) : (
                <div className="divide-y divide-zinc-800/60 max-h-[360px] overflow-y-auto custom-scrollbar">
                  {summary.recent_traces.map((trace) => (
                    <div
                      key={`${trace.trace_id}-${trace.timestamp}`}
                      className="flex flex-wrap items-center justify-between gap-2 p-4 hover:bg-zinc-800/20 transition-colors"
                    >
                      <div className="flex items-center gap-3 min-w-0">
                        <Badge variant="outline" className="font-mono text-[10px] text-zinc-400 border-zinc-700">
                          {trace.trace_id.slice(0, 12)}
                        </Badge>
                        <Badge variant="outline" className="text-[10px] text-blue-400 border-blue-500/20 bg-blue-500/10">
                          {trace.intent_category}
                        </Badge>
                        <span className="text-sm text-zinc-300 truncate">{trace.source}</span>
                        {trace.pii_detected && (
                          <Badge variant="outline" className="text-[10px] text-rose-400 border-rose-500/30 bg-rose-500/10">
                            PII Masked
                          </Badge>
                        )}
                        {trace.cache_hit && (
                          <Badge variant="outline" className="text-[10px] text-emerald-400 border-emerald-500/30 bg-emerald-500/10">
                            Cache Hit
                          </Badge>
                        )}
                      </div>
                      <div className="flex items-center gap-3 text-xs text-zinc-500">
                        <span>{trace.latency_ms.toFixed(1)} ms</span>
                        <span>conf {(trace.confidence * 100).toFixed(0)}%</span>
                        <span>{new Date(trace.timestamp).toLocaleTimeString()}</span>
                      </div>
                    </div>
                  ))}
                </div>
              )}
            </CardContent>
          </Card>
        </>
      )}
    </div>
  );
}
