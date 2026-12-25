import { useCallback, useEffect, useState, type FormEvent } from "react";
import {
  AlertCircle,
  Check,
  Copy,
  KeyRound,
  Loader2,
  Plus,
  RefreshCw,
  Trash2,
  X,
} from "lucide-react";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import {
  AVAILABLE_KEY_SCOPES,
  createApiKey,
  fetchApiKeys,
  revokeApiKey,
  type ApiKeyItem,
} from "@/lib/auth";

function formatDate(iso: string | null): string {
  if (!iso) return "Never";
  const d = new Date(iso);
  return Number.isNaN(d.getTime()) ? "N/A" : d.toLocaleDateString();
}

export default function ApiKeysPage() {
  const [keys, setKeys] = useState<ApiKeyItem[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  const [label, setLabel] = useState("");
  const [selectedScopes, setSelectedScopes] = useState<string[]>(["chat:invoke", "models:read"]);
  const [expiresDays, setExpiresDays] = useState("");
  const [creating, setCreating] = useState(false);

  // Held in memory ONLY until dismissed or unmounted — never persisted to storage.
  const [revealedKey, setRevealedKey] = useState<string | null>(null);
  const [copied, setCopied] = useState(false);
  const [revokingId, setRevokingId] = useState<string | null>(null);

  const loadKeys = useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      const rows = await fetchApiKeys();
      setKeys(rows);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to load API keys.");
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    let cancelled = false;
    const run = async () => {
      try {
        const rows = await fetchApiKeys();
        if (cancelled) return;
        setKeys(rows);
        setError(null);
      } catch (err) {
        if (cancelled) return;
        setError(err instanceof Error ? err.message : "Failed to load API keys.");
      } finally {
        if (!cancelled) setLoading(false);
      }
    };
    void run();
    return () => {
      cancelled = true;
      setRevealedKey(null);
    };
  }, []);

  const toggleScope = (scope: string) => {
    setSelectedScopes((prev) =>
      prev.includes(scope) ? prev.filter((s) => s !== scope) : [...prev, scope]
    );
  };

  const handleCreate = async (e: FormEvent) => {
    e.preventDefault();
    if (!label.trim() || selectedScopes.length === 0) return;
    setCreating(true);
    setError(null);
    setRevealedKey(null);
    setCopied(false);
    try {
      const parsedDays = expiresDays.trim() ? Number.parseInt(expiresDays.trim(), 10) : null;
      const created = await createApiKey({
        label: label.trim(),
        scopes: selectedScopes,
        expires_in_days: parsedDays && Number.isFinite(parsedDays) ? parsedDays : null,
      });
      setRevealedKey(created.api_key);
      setLabel("");
      setExpiresDays("");
      await loadKeys();
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to create API key.");
    } finally {
      setCreating(false);
    }
  };

  const handleCopy = async () => {
    if (!revealedKey) return;
    try {
      await navigator.clipboard.writeText(revealedKey);
      setCopied(true);
      setTimeout(() => setCopied(false), 2000);
    } catch {
      setError("Clipboard copy failed. Copy the key manually before dismissing.");
    }
  };

  const handleRevoke = async (keyId: string) => {
    setRevokingId(keyId);
    setError(null);
    try {
      await revokeApiKey(keyId);
      await loadKeys();
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to revoke API key.");
    } finally {
      setRevokingId(null);
    }
  };

  return (
    <div className="flex h-full w-full flex-col gap-6 overflow-auto bg-zinc-950 p-4 text-zinc-100 md:p-6">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h2 className="text-2xl font-bold tracking-tight">API Keys</h2>
          <p className="mt-0.5 text-sm text-zinc-500">
            Scoped keys for programmatic access to <code className="text-zinc-300">/v1/*</code>.
            Plaintext keys are shown once on creation and never stored in the browser.
          </p>
        </div>
        <Button variant="outline" size="sm" onClick={() => void loadKeys()} disabled={loading}>
          <RefreshCw className={`mr-1.5 h-3.5 w-3.5 ${loading ? "animate-spin" : ""}`} />
          Refresh
        </Button>
      </div>

      {revealedKey && (
        <Card className="border-emerald-500/40 bg-emerald-950/30">
          <CardHeader className="flex flex-row items-center justify-between pb-2">
            <CardTitle className="text-sm text-emerald-300">
              API Key Created — Copy Now (Shown Once)
            </CardTitle>
            <Button
              variant="ghost"
              size="sm"
              aria-label="Dismiss revealed key"
              onClick={() => setRevealedKey(null)}
            >
              <X className="h-4 w-4" />
            </Button>
          </CardHeader>
          <CardContent className="flex flex-wrap items-center gap-2">
            <code className="flex-1 break-all rounded-md border border-emerald-500/30 bg-zinc-950 px-3 py-2 text-xs text-emerald-200">
              {revealedKey}
            </code>
            <Button size="sm" variant="outline" onClick={() => void handleCopy()}>
              {copied ? (
                <Check className="mr-1.5 h-3.5 w-3.5 text-emerald-400" />
              ) : (
                <Copy className="mr-1.5 h-3.5 w-3.5" />
              )}
              {copied ? "Copied" : "Copy"}
            </Button>
          </CardContent>
        </Card>
      )}

      {error && (
        <div
          role="alert"
          className="flex items-center gap-2 rounded-md border border-rose-500/30 bg-rose-500/10 px-3 py-2 text-xs text-rose-300"
        >
          <AlertCircle className="h-4 w-4 shrink-0" />
          <span>{error}</span>
        </div>
      )}

      <div className="grid grid-cols-1 gap-4 lg:grid-cols-12">
        <Card className="border-zinc-800 bg-zinc-900/50 lg:col-span-4">
          <CardHeader className="border-b border-zinc-800/80 pb-3">
            <CardTitle className="flex items-center gap-2 text-sm">
              <Plus className="h-4 w-4 text-emerald-400" />
              Create API Key
            </CardTitle>
          </CardHeader>
          <CardContent className="pt-4">
            <form onSubmit={(e) => void handleCreate(e)} className="space-y-4">
              <div className="space-y-1">
                <label htmlFor="key-label" className="text-xs text-zinc-400">
                  Label
                </label>
                <Input
                  id="key-label"
                  value={label}
                  onChange={(e) => setLabel(e.target.value)}
                  placeholder="e.g. local-cli"
                  required
                  maxLength={100}
                  className="border-zinc-700 bg-zinc-950 text-zinc-100"
                />
              </div>

              <div className="space-y-1">
                <label htmlFor="key-expiry" className="text-xs text-zinc-400">
                  Expires in days (optional)
                </label>
                <Input
                  id="key-expiry"
                  type="number"
                  min={1}
                  max={3650}
                  value={expiresDays}
                  onChange={(e) => setExpiresDays(e.target.value)}
                  placeholder="90"
                  className="border-zinc-700 bg-zinc-950 text-zinc-100"
                />
              </div>

              <div className="space-y-2">
                <p className="text-xs text-zinc-400">Scopes</p>
                <div className="grid grid-cols-1 gap-1.5 sm:grid-cols-2">
                  {AVAILABLE_KEY_SCOPES.map((scope) => (
                    <label
                      key={scope}
                      className="flex cursor-pointer items-center gap-2 rounded border border-zinc-800 bg-zinc-950/60 px-2.5 py-1.5 text-xs text-zinc-300"
                    >
                      <input
                        type="checkbox"
                        checked={selectedScopes.includes(scope)}
                        onChange={() => toggleScope(scope)}
                        className="accent-emerald-500"
                      />
                      <span className="truncate">{scope}</span>
                    </label>
                  ))}
                </div>
              </div>

              <Button
                type="submit"
                className="w-full"
                disabled={creating || !label.trim() || selectedScopes.length === 0}
              >
                {creating && <Loader2 className="mr-2 h-4 w-4 animate-spin" />}
                Create Key
              </Button>
            </form>
          </CardContent>
        </Card>

        <Card className="border-zinc-800 bg-zinc-900/50 lg:col-span-8">
          <CardHeader className="border-b border-zinc-800/80 pb-3">
            <CardTitle className="flex items-center gap-2 text-sm">
              <KeyRound className="h-4 w-4 text-blue-400" />
              Workspace Keys ({keys.length})
            </CardTitle>
          </CardHeader>
          <CardContent className="pt-4">
            {loading ? (
              <div className="flex items-center justify-center py-8 text-sm text-zinc-400">
                <Loader2 className="mr-2 h-4 w-4 animate-spin" />
                Loading API keys...
              </div>
            ) : keys.length === 0 ? (
              <p className="py-8 text-center text-sm text-zinc-500">
                No API keys created in this workspace yet.
              </p>
            ) : (
              <div className="space-y-3">
                {keys.map((item) => {
                  const isRevoked = Boolean(item.revoked_at);
                  return (
                    <div
                      key={item.id}
                      className="flex flex-wrap items-start justify-between gap-3 rounded-lg border border-zinc-800 bg-zinc-950/60 p-3.5"
                    >
                      <div className="space-y-1.5 min-w-0">
                        <div className="flex flex-wrap items-center gap-2">
                          <span className="font-medium text-sm text-zinc-100">{item.label}</span>
                          <Badge
                            variant="outline"
                            className={
                              isRevoked
                                ? "border-rose-500/30 bg-rose-500/10 text-rose-300 text-[10px]"
                                : "border-emerald-500/30 bg-emerald-500/10 text-emerald-300 text-[10px]"
                            }
                          >
                            {isRevoked ? "revoked" : "active"}
                          </Badge>
                        </div>
                        <p className="font-mono text-xs text-zinc-400">{item.key_prefix}...</p>
                        <div className="flex flex-wrap gap-1">
                          {item.scopes.map((sc) => (
                            <Badge
                              key={sc}
                              variant="outline"
                              className="border-zinc-700 text-zinc-300 text-[10px]"
                            >
                              {sc}
                            </Badge>
                          ))}
                        </div>
                        <p className="text-[11px] text-zinc-500">
                          Created: {formatDate(item.created_at)} · Expires:{" "}
                          {formatDate(item.expires_at)} · Last used: {formatDate(item.last_used_at)}
                        </p>
                      </div>

                      <Button
                        variant="outline"
                        size="sm"
                        disabled={isRevoked || revokingId === item.id}
                        onClick={() => void handleRevoke(item.id)}
                        className="border-rose-500/30 text-rose-300 hover:bg-rose-500/10"
                      >
                        {revokingId === item.id ? (
                          <Loader2 className="mr-1.5 h-3.5 w-3.5 animate-spin" />
                        ) : (
                          <Trash2 className="mr-1.5 h-3.5 w-3.5" />
                        )}
                        Revoke
                      </Button>
                    </div>
                  );
                })}
              </div>
            )}
          </CardContent>
        </Card>
      </div>
    </div>
  );
}
