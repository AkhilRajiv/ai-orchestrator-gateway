import { useEffect, useState } from "react";
import { Link } from "react-router-dom";
import {
  Activity,
  Cpu,
  KeyRound,
  Loader2,
  MessageSquare,
  RefreshCw,
  UserCheck,
} from "lucide-react";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { useAuth } from "@/components/auth/AuthContext";
import { fetchApiKeys, type ApiKeyItem } from "@/lib/auth";
import { fetchV1Models, type V1ModelItem } from "@/lib/v1";
import { fetchObservabilitySummary, type ObservabilitySummary } from "@/lib/api";

export default function DashboardPage() {
  const { user } = useAuth();
  const [models, setModels] = useState<V1ModelItem[] | null>(null);
  const [modelsErr, setModelsErr] = useState<string | null>(null);

  const [keys, setKeys] = useState<ApiKeyItem[] | null>(null);
  const [keysErr, setKeysErr] = useState<string | null>(null);

  const [obs, setObs] = useState<ObservabilitySummary | null>(null);
  const [obsErr, setObsErr] = useState<string | null>(null);
  const [loading, setLoading] = useState(true);

  const loadAll = async () => {
    setLoading(true);
    setModelsErr(null);
    setKeysErr(null);
    setObsErr(null);

    const [mRes, kRes, oRes] = await Promise.allSettled([
      fetchV1Models(),
      fetchApiKeys(),
      fetchObservabilitySummary(),
    ]);

    if (mRes.status === "fulfilled") {
      setModels(mRes.value);
    } else {
      setModels(null);
      setModelsErr(mRes.reason instanceof Error ? mRes.reason.message : "Unavailable");
    }

    if (kRes.status === "fulfilled") {
      setKeys(kRes.value);
    } else {
      setKeys(null);
      setKeysErr(kRes.reason instanceof Error ? kRes.reason.message : "Unavailable");
    }

    if (oRes.status === "fulfilled") {
      setObs(oRes.value);
    } else {
      setObs(null);
      setObsErr(oRes.reason instanceof Error ? oRes.reason.message : "Restricted or unavailable");
    }

    setLoading(false);
  };

  useEffect(() => {
    let cancelled = false;
    const run = async () => {
      const [mRes, kRes, oRes] = await Promise.allSettled([
        fetchV1Models(),
        fetchApiKeys(),
        fetchObservabilitySummary(),
      ]);
      if (cancelled) return;

      if (mRes.status === "fulfilled") {
        setModels(mRes.value);
        setModelsErr(null);
      } else {
        setModels(null);
        setModelsErr(mRes.reason instanceof Error ? mRes.reason.message : "Unavailable");
      }

      if (kRes.status === "fulfilled") {
        setKeys(kRes.value);
        setKeysErr(null);
      } else {
        setKeys(null);
        setKeysErr(kRes.reason instanceof Error ? kRes.reason.message : "Unavailable");
      }

      if (oRes.status === "fulfilled") {
        setObs(oRes.value);
        setObsErr(null);
      } else {
        setObs(null);
        setObsErr(oRes.reason instanceof Error ? oRes.reason.message : "Restricted or unavailable");
      }
      setLoading(false);
    };
    void run();
    return () => {
      cancelled = true;
    };
  }, []);

  const activeKeyCount = keys ? keys.filter((k) => !k.revoked_at).length : null;
  const revokedKeyCount = keys ? keys.filter((k) => Boolean(k.revoked_at)).length : null;

  return (
    <div className="flex h-full w-full flex-col gap-6 overflow-auto bg-zinc-950 p-4 text-zinc-100 md:p-6">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h2 className="text-2xl font-bold tracking-tight">Gateway Dashboard</h2>
          <p className="mt-0.5 text-sm text-zinc-500">
            Live workspace, model availability, API keys, and service health (no fabricated metrics).
          </p>
        </div>
        <div className="flex items-center gap-2">
          <Button variant="outline" size="sm" onClick={() => void loadAll()} disabled={loading}>
            <RefreshCw className={`mr-1.5 h-3.5 w-3.5 ${loading ? "animate-spin" : ""}`} />
            Refresh
          </Button>
          <Button asChild size="sm">
            <Link to="/playground">
              <MessageSquare className="mr-1.5 h-3.5 w-3.5" />
              Open Playground
            </Link>
          </Button>
        </div>
      </div>

      <div className="grid grid-cols-1 gap-4 md:grid-cols-2 lg:grid-cols-4">
        <Card className="border-zinc-800 bg-zinc-900/50">
          <CardHeader className="pb-2">
            <CardTitle className="flex items-center gap-2 text-xs font-medium text-zinc-400">
              <UserCheck className="h-3.5 w-3.5 text-emerald-400" />
              Workspace
            </CardTitle>
          </CardHeader>
          <CardContent className="space-y-1">
            <p className="truncate text-base font-semibold text-zinc-100">
              {user?.tenant_name ?? "N/A"}
            </p>
            <div className="flex items-center gap-2 text-xs text-zinc-500">
              <span>{user?.role ?? "N/A"}</span>
              <span>·</span>
              <span className="truncate">{user?.email ?? "N/A"}</span>
            </div>
          </CardContent>
        </Card>

        <Card className="border-zinc-800 bg-zinc-900/50">
          <CardHeader className="pb-2">
            <CardTitle className="flex items-center gap-2 text-xs font-medium text-zinc-400">
              <Cpu className="h-3.5 w-3.5 text-blue-400" />
              Available Models
            </CardTitle>
          </CardHeader>
          <CardContent className="space-y-1">
            {loading ? (
              <Loader2 className="h-4 w-4 animate-spin text-zinc-500" />
            ) : modelsErr ? (
              <p className="text-xs text-amber-400">{modelsErr}</p>
            ) : (
              <>
                <p className="text-2xl font-bold text-zinc-100">{models?.length ?? "N/A"}</p>
                <p className="text-xs text-zinc-500">From live /v1/models</p>
              </>
            )}
          </CardContent>
        </Card>

        <Card className="border-zinc-800 bg-zinc-900/50">
          <CardHeader className="pb-2">
            <CardTitle className="flex items-center gap-2 text-xs font-medium text-zinc-400">
              <KeyRound className="h-3.5 w-3.5 text-purple-400" />
              API Keys
            </CardTitle>
          </CardHeader>
          <CardContent className="space-y-1">
            {loading ? (
              <Loader2 className="h-4 w-4 animate-spin text-zinc-500" />
            ) : keysErr ? (
              <p className="text-xs text-amber-400">{keysErr}</p>
            ) : (
              <>
                <p className="text-2xl font-bold text-zinc-100">{activeKeyCount ?? "N/A"}</p>
                <p className="text-xs text-zinc-500">
                  Active · {revokedKeyCount ?? "N/A"} revoked
                </p>
              </>
            )}
          </CardContent>
        </Card>

        <Card className="border-zinc-800 bg-zinc-900/50">
          <CardHeader className="pb-2">
            <CardTitle className="flex items-center gap-2 text-xs font-medium text-zinc-400">
              <Activity className="h-3.5 w-3.5 text-emerald-400" />
              Gateway Status
            </CardTitle>
          </CardHeader>
          <CardContent className="space-y-1">
            {loading ? (
              <Loader2 className="h-4 w-4 animate-spin text-zinc-500" />
            ) : obs ? (
              <>
                <Badge
                  variant="outline"
                  className={
                    obs.overall_status === "healthy"
                      ? "border-emerald-500/30 bg-emerald-500/10 text-emerald-300"
                      : "border-amber-500/30 bg-amber-500/10 text-amber-300"
                  }
                >
                  {obs.overall_status}
                </Badge>
                <p className="text-xs text-zinc-500">
                  Requests: {obs.requests.total} · Avg latency: {obs.latency.avg_ms} ms
                </p>
              </>
            ) : (
              <p className="text-xs text-zinc-500">{obsErr || "Admin access required"}</p>
            )}
          </CardContent>
        </Card>
      </div>

      <div className="grid grid-cols-1 gap-4 lg:grid-cols-2">
        <Card className="border-zinc-800 bg-zinc-900/50">
          <CardHeader className="flex flex-row items-center justify-between border-b border-zinc-800/80 pb-3">
            <CardTitle className="text-sm">Configured Models</CardTitle>
            <Link to="/playground" className="text-xs text-emerald-400 hover:underline">
              Test in Playground
            </Link>
          </CardHeader>
          <CardContent className="pt-4">
            {modelsErr ? (
              <p className="text-xs text-amber-400">{modelsErr}</p>
            ) : !models || models.length === 0 ? (
              <p className="text-xs text-zinc-500">No models registered on the gateway.</p>
            ) : (
              <div className="space-y-2">
                {models.map((m) => (
                  <div
                    key={`${m.owned_by}:${m.id}`}
                    className="flex flex-wrap items-center justify-between gap-2 rounded-md border border-zinc-800 bg-zinc-950/60 px-3 py-2 text-xs"
                  >
                    <div>
                      <p className="font-mono text-zinc-200">{m.id}</p>
                      <p className="text-zinc-500">Provider: {m.owned_by}</p>
                    </div>
                    <Badge variant="outline" className="border-zinc-700 text-zinc-300 text-[10px]">
                      {m.x_gateway?.privacy_tier ?? "unknown"}
                    </Badge>
                  </div>
                ))}
              </div>
            )}
          </CardContent>
        </Card>

        <Card className="border-zinc-800 bg-zinc-900/50">
          <CardHeader className="flex flex-row items-center justify-between border-b border-zinc-800/80 pb-3">
            <CardTitle className="text-sm">Usage Analytics Notice</CardTitle>
            <Link to="/keys" className="text-xs text-emerald-400 hover:underline">
              Manage Keys
            </Link>
          </CardHeader>
          <CardContent className="space-y-2 pt-4 text-xs text-zinc-400">
            <p>
              Per-tenant historical usage/cost chart APIs are not exposed by the backend yet.
              Live process request counters are shown above only when observability access is enabled.
            </p>
            <p className="text-zinc-500">
              Your active session scopes: {(user?.scopes || []).join(", ") || "none"}
            </p>
          </CardContent>
        </Card>
      </div>
    </div>
  );
}
