export const API_BASE_URL =
  (import.meta.env.VITE_API_BASE_URL as string | undefined)?.replace(/\/+$/, "") ||
  "http://localhost:8000";

export interface DependencyHealthEntry {
  status: string;
  detail?: string;
  url?: string | null;
  device?: string;
  model_id?: string;
  model?: string;
  model_status?: string;
  busy?: boolean;
  circuit_breaker_state?: string;
  version?: string;
  exporter?: string;
  configured?: boolean;
  driver?: string | null;
  http_status?: number;
}

export interface RecentTraceItem {
  trace_id: string;
  timestamp: string;
  outcome: string;
  source: string;
  intent_category: string;
  cache_hit: boolean;
  pii_detected: boolean;
  latency_ms: number;
  confidence: number;
  reason_codes: string[];
}

export interface ObservabilitySummary {
  timestamp: string;
  overall_status: string;
  metrics_source: string;
  durable_history_enabled: boolean;
  uptime_seconds: number;
  requests: {
    total: number;
    successful: number;
    failed: number;
    blocked: number;
    avg_throughput_rps: number;
    throughput_unit: string;
  };
  cache: {
    hits: number;
    misses: number;
    rag_near_misses: number;
    bypassed_pii: number;
    bypassed_followup?: number;
    bypassed_blocked: number;
    hit_ratio: number;
    exact_threshold: number;
    near_miss_threshold: number;
  };
  latency: {
    avg_ms: number;
    recent_avg_ms: number;
    sample_count: number;
    by_source_ms: Record<string, number>;
    unit: string;
  };
  routing: {
    by_group: Record<string, number>;
    by_source: Record<string, number>;
  };
  gpu: {
    active_tasks: number;
    queued_requests: number;
    saturated: boolean;
    saturation_value: number;
    device: string;
    model_id: string;
    semaphore_locked: boolean;
  };
  circuit_breaker: {
    state: string;
    state_code: number;
  };
  dlq_size: number;
  pii_detections_by_type: Record<string, number>;
  recent_traces: RecentTraceItem[];
  recent_traces_storage: string;
  dependencies: Record<string, DependencyHealthEntry>;
}

export interface DlqItem {
  task_id: string;
  trace_id: string | null;
  created_at: string | null;
  category: string;
  error_category: string;
  reasons: string[];
  confidence: number;
  retry_count: number;
  max_retries: number;
  status: string;
  pii_detected: boolean;
  prompt_hash: string;
  prompt_length: number;
  retryable: boolean;
  last_retried_at: string | null;
  last_error: string | null;
}

export interface DlqListResponse {
  timestamp: string;
  total: number;
  limit: number;
  offset: number;
  items: DlqItem[];
}

export interface DlqActionResponse {
  status: string;
  task_id: string;
  retry_count?: number;
  max_retries?: number;
  remaining_dlq_size?: number;
  item?: DlqItem;
}

async function parseErrorDetail(resp: Response): Promise<string> {
  try {
    const data = (await resp.json()) as { detail?: string };
    if (data && typeof data.detail === "string") {
      return data.detail;
    }
  } catch {
    // ignore JSON parse failure
  }
  return `HTTP ${resp.status}`;
}

export async function fetchObservabilitySummary(): Promise<ObservabilitySummary> {
  const resp = await fetch(`${API_BASE_URL}/api/v1/observability/summary`, {
    credentials: "include",
  });
  if (!resp.ok) {
    throw new Error(await parseErrorDetail(resp));
  }
  return (await resp.json()) as ObservabilitySummary;
}

export async function fetchDlqItems(params: {
  limit?: number;
  offset?: number;
  q?: string;
}): Promise<DlqListResponse> {
  const search = new URLSearchParams();
  if (params.limit !== undefined) search.set("limit", String(params.limit));
  if (params.offset !== undefined) search.set("offset", String(params.offset));
  if (params.q && params.q.trim()) search.set("q", params.q.trim());
  const resp = await fetch(`${API_BASE_URL}/api/v1/dlq?${search.toString()}`, {
    credentials: "include",
  });
  if (!resp.ok) {
    throw new Error(await parseErrorDetail(resp));
  }
  return (await resp.json()) as DlqListResponse;
}

export async function retryDlqItem(taskId: string): Promise<DlqActionResponse> {
  const resp = await fetch(`${API_BASE_URL}/api/v1/dlq/${encodeURIComponent(taskId)}/retry`, {
    method: "POST",
    credentials: "include",
  });
  if (!resp.ok) {
    throw new Error(await parseErrorDetail(resp));
  }
  return (await resp.json()) as DlqActionResponse;
}

export async function deleteDlqItem(taskId: string): Promise<DlqActionResponse> {
  const resp = await fetch(`${API_BASE_URL}/api/v1/dlq/${encodeURIComponent(taskId)}`, {
    method: "DELETE",
    credentials: "include",
  });
  if (!resp.ok) {
    throw new Error(await parseErrorDetail(resp));
  }
  return (await resp.json()) as DlqActionResponse;
}
