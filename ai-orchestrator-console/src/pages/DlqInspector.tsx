import { useCallback, useEffect, useState } from "react";
import {
  AlertOctagon,
  RefreshCcw,
  Trash2,
  Search,
  Clock,
  ShieldAlert,
  FileWarning,
  Terminal,
  Loader2,
  CheckCircle2,
  AlertTriangle,
} from "lucide-react";
import { Card, CardHeader, CardContent } from "@/components/ui/card";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { ScrollArea } from "@/components/ui/scroll-area";
import {
  deleteDlqItem,
  fetchDlqItems,
  retryDlqItem,
  type DlqItem,
} from "@/lib/api";

const PAGE_SIZE = 20;

const ERROR_BADGE_CLASS = (errorCategory: string): string => {
  if (["guardrail_block", "inference_error", "corrupt_record"].includes(errorCategory)) {
    return "bg-rose-500/10 text-rose-400 border-rose-500/20";
  }
  if (["structural_failure", "truncated", "invalid_confidence"].includes(errorCategory)) {
    return "bg-orange-500/10 text-orange-400 border-orange-500/20";
  }
  return "bg-amber-500/10 text-amber-400 border-amber-500/20";
};

export default function DlqInspector() {
  const [items, setItems] = useState<DlqItem[]>([]);
  const [total, setTotal] = useState(0);
  const [offset, setOffset] = useState(0);
  const [query, setQuery] = useState("");
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [feedback, setFeedback] = useState<{ kind: "ok" | "err"; text: string } | null>(null);
  const [busyTaskId, setBusyTaskId] = useState<string | null>(null);
  const [confirmDeleteId, setConfirmDeleteId] = useState<string | null>(null);

  const loadItems = useCallback(async () => {
    setLoading(true);
    try {
      const data = await fetchDlqItems({ limit: PAGE_SIZE, offset, q: query });
      setItems(data.items);
      setTotal(data.total);
      setError(null);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to load DLQ records.");
    } finally {
      setLoading(false);
    }
  }, [offset, query]);

  useEffect(() => {
    let cancelled = false;
    const run = async () => {
      try {
        const data = await fetchDlqItems({ limit: PAGE_SIZE, offset, q: query });
        if (cancelled) return;
        setItems(data.items);
        setTotal(data.total);
        setError(null);
      } catch (err) {
        if (cancelled) return;
        setError(err instanceof Error ? err.message : "Failed to load DLQ records.");
      } finally {
        if (!cancelled) setLoading(false);
      }
    };
    void run();
    return () => {
      cancelled = true;
    };
  }, [offset, query]);

  const handleRetry = async (item: DlqItem) => {
    setBusyTaskId(item.task_id);
    setFeedback(null);
    try {
      const res = await retryDlqItem(item.task_id);
      setFeedback({
        kind: "ok",
        text: `Retry enqueued for ${item.task_id} (attempt ${res.retry_count}/${res.max_retries}).`,
      });
      await loadItems();
    } catch (err) {
      setFeedback({
        kind: "err",
        text: err instanceof Error ? err.message : "Retry failed.",
      });
    } finally {
      setBusyTaskId(null);
    }
  };

  const handleDelete = async (taskId: string) => {
    setBusyTaskId(taskId);
    setFeedback(null);
    try {
      await deleteDlqItem(taskId);
      setConfirmDeleteId(null);
      setFeedback({ kind: "ok", text: `Acknowledged and deleted ${taskId}.` });
      await loadItems();
    } catch (err) {
      setFeedback({
        kind: "err",
        text: err instanceof Error ? err.message : "Delete failed.",
      });
    } finally {
      setBusyTaskId(null);
    }
  };

  const hasPrev = offset > 0;
  const hasNext = offset + PAGE_SIZE < total;

  return (
    <div className="flex flex-col h-full w-full bg-zinc-950 p-6 overflow-hidden text-zinc-100 font-sans gap-5">
      {/* Header & Controls */}
      <div className="flex flex-wrap justify-between items-end gap-4 pb-1">
        <div>
          <h2 className="text-2xl font-bold tracking-tight text-zinc-100 flex items-center gap-2">
            <AlertOctagon className="h-6 w-6 text-rose-500" />
            Dead Letter Queue
          </h2>
          <p className="text-sm text-zinc-500 mt-1">
            Live Redis DLQ records (PII-safe metadata only; {total} total)
          </p>
        </div>

        <div className="flex items-center gap-3">
          <div className="relative w-64">
            <Search className="absolute left-2.5 top-2.5 h-4 w-4 text-zinc-500" />
            <Input
              value={query}
              onChange={(e) => {
                setOffset(0);
                setQuery(e.target.value);
              }}
              placeholder="Search task ID, trace, category..."
              className="pl-9 bg-zinc-900/50 border-zinc-800 text-zinc-200 placeholder:text-zinc-600 focus-visible:ring-1 focus-visible:ring-rose-500/50"
            />
          </div>
          <Button
            variant="outline"
            onClick={() => void loadItems()}
            disabled={loading}
            className="bg-zinc-900/50 border-zinc-800 text-zinc-300 hover:bg-zinc-800 hover:text-zinc-100"
          >
            <RefreshCcw className={`h-4 w-4 mr-2 ${loading ? "animate-spin" : ""}`} />
            Sync Redis
          </Button>
        </div>
      </div>

      {/* Feedback Banner */}
      {feedback && (
        <div
          className={`flex items-center gap-2 rounded-lg border px-4 py-2.5 text-sm ${
            feedback.kind === "ok"
              ? "border-emerald-500/30 bg-emerald-500/10 text-emerald-300"
              : "border-rose-500/30 bg-rose-500/10 text-rose-300"
          }`}
        >
          {feedback.kind === "ok" ? (
            <CheckCircle2 className="h-4 w-4 shrink-0" />
          ) : (
            <AlertTriangle className="h-4 w-4 shrink-0" />
          )}
          <span>{feedback.text}</span>
        </div>
      )}

      {/* Error State */}
      {error && (
        <div className="flex items-center gap-2 rounded-lg border border-rose-500/30 bg-rose-500/10 px-4 py-3 text-sm text-rose-300">
          <AlertTriangle className="h-4 w-4 shrink-0" />
          <span>{error}</span>
        </div>
      )}

      {/* Main List Area */}
      <Card className="flex-1 flex flex-col border-zinc-800 bg-zinc-900/50 shadow-xl overflow-hidden min-h-0">
        <CardHeader className="py-3 px-4 border-b border-zinc-800/80 bg-zinc-950/30 shrink-0">
          <div className="grid grid-cols-12 gap-4 text-xs font-semibold text-zinc-500 uppercase tracking-wider">
            <div className="col-span-2">Task / Trace</div>
            <div className="col-span-2">Created</div>
            <div className="col-span-2">Error Category</div>
            <div className="col-span-4">Details (PII-Safe)</div>
            <div className="col-span-2 text-right">Actions</div>
          </div>
        </CardHeader>

        <CardContent className="flex-1 p-0 overflow-hidden min-h-0">
          <ScrollArea className="h-full w-full">
            {loading && items.length === 0 ? (
              <div className="p-8 text-center text-sm text-zinc-400 flex items-center justify-center gap-2">
                <Loader2 className="h-4 w-4 animate-spin" />
                Loading DLQ records from Redis...
              </div>
            ) : items.length === 0 ? (
              <div className="p-10 text-center text-sm text-zinc-500">
                No Dead Letter Queue records found. Failed audit tasks will appear here automatically.
              </div>
            ) : (
              <div className="flex flex-col divide-y divide-zinc-800/60">
                {items.map((item) => {
                  const isBusy = busyTaskId === item.task_id;
                  const confirming = confirmDeleteId === item.task_id;
                  return (
                    <div
                      key={item.task_id}
                      className="grid grid-cols-12 gap-4 p-4 items-start hover:bg-zinc-800/20 transition-colors"
                    >
                      {/* Task / Trace ID */}
                      <div className="col-span-2 space-y-1 min-w-0">
                        <div className="flex items-center gap-1.5">
                          <Terminal className="h-3.5 w-3.5 text-zinc-500 shrink-0" />
                          <span className="font-mono text-xs text-zinc-200 truncate" title={item.task_id}>
                            {item.task_id}
                          </span>
                        </div>
                        {item.trace_id && (
                          <div className="font-mono text-[10px] text-zinc-500 truncate" title={item.trace_id}>
                            trace: {item.trace_id.slice(0, 12)}
                          </div>
                        )}
                      </div>

                      {/* Timestamp */}
                      <div className="col-span-2 flex items-start gap-1.5 text-zinc-500">
                        <Clock className="h-3.5 w-3.5 mt-0.5 shrink-0" />
                        <div className="text-xs">
                          <div>{item.created_at ? new Date(item.created_at).toLocaleString() : "legacy"}</div>
                          <div className="text-[10px] text-zinc-600">
                            retries: {item.retry_count}/{item.max_retries} • {item.status}
                          </div>
                        </div>
                      </div>

                      {/* Error Category Badge */}
                      <div className="col-span-2 space-y-1">
                        <Badge variant="outline" className={`text-[10px] ${ERROR_BADGE_CLASS(item.error_category)}`}>
                          {item.error_category}
                        </Badge>
                        <div className="text-[11px] text-zinc-500">{item.category}</div>
                      </div>

                      {/* PII-Safe Metadata */}
                      <div className="col-span-4 flex flex-col gap-1.5">
                        <div className="bg-zinc-950 rounded border border-zinc-800 p-2 text-xs text-zinc-400 font-mono">
                          hash: {item.prompt_hash || "n/a"} • len: {item.prompt_length} • conf: {(item.confidence * 100).toFixed(1)}%
                        </div>
                        <div className="flex items-start gap-1.5 text-xs text-zinc-500">
                          {item.pii_detected ? (
                            <ShieldAlert className="h-3.5 w-3.5 text-rose-500 shrink-0 mt-0.5" />
                          ) : (
                            <FileWarning className="h-3.5 w-3.5 text-amber-500 shrink-0 mt-0.5" />
                          )}
                          <span>
                            {item.reasons.length > 0 ? item.reasons.join(", ") : "AUDIT_FAILURE"}
                            {item.pii_detected ? " (PII prompt withheld; not auto-retryable)" : ""}
                          </span>
                        </div>
                        {item.last_error && (
                          <div className="text-[11px] text-rose-400">{item.last_error}</div>
                        )}
                      </div>

                      {/* Actions */}
                      <div className="col-span-2 flex justify-end items-center gap-2">
                        {confirming ? (
                          <>
                            <Button
                              size="sm"
                              variant="destructive"
                              disabled={isBusy}
                              onClick={() => void handleDelete(item.task_id)}
                              className="h-7 text-xs px-2"
                            >
                              {isBusy ? <Loader2 className="h-3 w-3 animate-spin" /> : "Confirm"}
                            </Button>
                            <Button
                              size="sm"
                              variant="ghost"
                              disabled={isBusy}
                              onClick={() => setConfirmDeleteId(null)}
                              className="h-7 text-xs px-2 text-zinc-400"
                            >
                              Cancel
                            </Button>
                          </>
                        ) : (
                          <>
                            <Button
                              size="sm"
                              variant="outline"
                              disabled={isBusy || !item.retryable || item.pii_detected || item.retry_count >= item.max_retries}
                              title={
                                !item.retryable || item.pii_detected
                                  ? "Non-retryable record (PII or legacy metadata-only item)"
                                  : "Retry audit task"
                              }
                              onClick={() => void handleRetry(item)}
                              className="h-8 px-2.5 text-xs bg-zinc-950 border-zinc-800 text-zinc-300 hover:text-emerald-400"
                            >
                              {isBusy ? (
                                <Loader2 className="h-3.5 w-3.5 animate-spin" />
                              ) : (
                                <RefreshCcw className="h-3.5 w-3.5 mr-1" />
                              )}
                              Retry
                            </Button>
                            <Button
                              size="icon"
                              variant="ghost"
                              disabled={isBusy}
                              title="Acknowledge and delete record"
                              onClick={() => setConfirmDeleteId(item.task_id)}
                              className="h-8 w-8 text-zinc-400 hover:text-rose-400 hover:bg-rose-400/10"
                            >
                              <Trash2 className="h-4 w-4" />
                            </Button>
                          </>
                        )}
                      </div>
                    </div>
                  );
                })}
              </div>
            )}
          </ScrollArea>
        </CardContent>

        {/* Pagination */}
        <div className="flex items-center justify-between px-4 py-2.5 border-t border-zinc-800/80 bg-zinc-950/40 text-xs text-zinc-400 shrink-0">
          <span>
            Showing {items.length === 0 ? 0 : offset + 1}-{offset + items.length} of {total}
          </span>
          <div className="flex gap-2">
            <Button
              size="sm"
              variant="outline"
              disabled={!hasPrev || loading}
              onClick={() => setOffset((o) => Math.max(0, o - PAGE_SIZE))}
              className="h-7 px-3 text-xs border-zinc-800 bg-zinc-900/50"
            >
              Previous
            </Button>
            <Button
              size="sm"
              variant="outline"
              disabled={!hasNext || loading}
              onClick={() => setOffset((o) => o + PAGE_SIZE)}
              className="h-7 px-3 text-xs border-zinc-800 bg-zinc-900/50"
            >
              Next
            </Button>
          </div>
        </div>
      </Card>
    </div>
  );
}
