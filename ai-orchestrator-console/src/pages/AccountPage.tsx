import { useState, type FormEvent } from "react";
import { Link, useNavigate } from "react-router-dom";
import { Loader2, LogOut, Shield, UserCheck } from "lucide-react";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { useAuth } from "@/components/auth/AuthContext";
import { updateProfile } from "@/lib/auth";

export default function AccountPage() {
  const navigate = useNavigate();
  const { user, loading, authUnavailable, refreshSession, logout } = useAuth();
  const [displayName, setDisplayName] = useState<string | null>(null);
  const [saving, setSaving] = useState(false);
  const [message, setMessage] = useState<{ kind: "ok" | "err"; text: string } | null>(null);

  if (loading) {
    return (
      <div className="flex h-full w-full items-center justify-center bg-zinc-950 text-sm text-zinc-400">
        <Loader2 className="mr-2 h-4 w-4 animate-spin" />
        Checking session...
      </div>
    );
  }

  if (!user) {
    return (
      <div className="flex h-full w-full items-center justify-center bg-zinc-950 p-6 text-zinc-100">
        <Card className="w-full max-w-md border-zinc-800 bg-zinc-900/50">
          <CardHeader>
            <CardTitle className="flex items-center gap-2 text-base">
              <Shield className="h-4 w-4 text-amber-400" />
              Not Signed In
            </CardTitle>
          </CardHeader>
          <CardContent className="space-y-4 text-sm text-zinc-400">
            <p>
              {authUnavailable
                ? "Authentication API is currently unavailable (PostgreSQL V2 store may not be enabled in local dev)."
                : "Sign in or redeem an invitation to access your personal workspace profile."}
            </p>
            <Button asChild className="w-full">
              <Link to="/login">Go to Sign In</Link>
            </Button>
          </CardContent>
        </Card>
      </div>
    );
  }

  const effectiveDisplayName = displayName ?? user.display_name;

  const handleSave = async (e: FormEvent) => {
    e.preventDefault();
    setSaving(true);
    setMessage(null);
    try {
      await updateProfile(effectiveDisplayName.trim());
      await refreshSession();
      setDisplayName(null);
      setMessage({ kind: "ok", text: "Profile updated." });
    } catch (err) {
      setMessage({
        kind: "err",
        text: err instanceof Error ? err.message : "Failed to update profile.",
      });
    } finally {
      setSaving(false);
    }
  };

  const handleLogout = async () => {
    await logout();
    navigate("/login");
  };

  return (
    <div className="flex h-full w-full flex-col gap-6 overflow-auto bg-zinc-950 p-6 text-zinc-100">
      <div className="flex flex-wrap items-center justify-between gap-4">
        <div>
          <h2 className="text-2xl font-bold tracking-tight">Account &amp; Workspace</h2>
          <p className="mt-1 text-sm text-zinc-500">
            Authenticated server-side session (tokens are never stored in localStorage).
          </p>
        </div>
        <Button variant="outline" size="sm" onClick={() => void handleLogout()}>
          <LogOut className="mr-1.5 h-3.5 w-3.5" />
          Sign Out
        </Button>
      </div>

      <div className="grid max-w-3xl grid-cols-1 gap-4 md:grid-cols-2">
        <Card className="border-zinc-800 bg-zinc-900/50">
          <CardHeader className="border-b border-zinc-800/80 pb-3">
            <CardTitle className="flex items-center gap-2 text-sm">
              <UserCheck className="h-4 w-4 text-emerald-400" />
              Active Identity
            </CardTitle>
          </CardHeader>
          <CardContent className="space-y-2 pt-4 text-sm">
            <div className="flex justify-between">
              <span className="text-zinc-500">Email</span>
              <span className="text-zinc-200">{user.email}</span>
            </div>
            <div className="flex justify-between">
              <span className="text-zinc-500">Workspace</span>
              <span className="text-zinc-200">{user.tenant_name}</span>
            </div>
            <div className="flex justify-between items-center">
              <span className="text-zinc-500">Role</span>
              <Badge variant="outline" className="border-blue-500/30 bg-blue-500/10 text-blue-300 text-[10px]">
                {user.role}
              </Badge>
            </div>
            {user.is_platform_admin && (
              <div className="flex justify-between items-center">
                <span className="text-zinc-500">Platform</span>
                <Badge variant="outline" className="border-emerald-500/30 bg-emerald-500/10 text-emerald-300 text-[10px]">
                  admin
                </Badge>
              </div>
            )}
          </CardContent>
        </Card>

        <Card className="border-zinc-800 bg-zinc-900/50">
          <CardHeader className="border-b border-zinc-800/80 pb-3">
            <CardTitle className="text-sm">Update Profile</CardTitle>
          </CardHeader>
          <CardContent className="pt-4">
            <form onSubmit={(e) => void handleSave(e)} className="space-y-3">
              <div className="space-y-1">
                <label htmlFor="profile-display-name" className="text-xs text-zinc-400">
                  Display Name
                </label>
                <Input
                  id="profile-display-name"
                  value={effectiveDisplayName}
                  onChange={(e) => setDisplayName(e.target.value)}
                  placeholder={user.display_name}
                  required
                  className="border-zinc-700 bg-zinc-950 text-zinc-100"
                />
              </div>
              {message && (
                <p className={`text-xs ${message.kind === "ok" ? "text-emerald-400" : "text-rose-400"}`}>
                  {message.text}
                </p>
              )}
              <Button type="submit" size="sm" disabled={saving}>
                {saving && <Loader2 className="mr-1.5 h-3.5 w-3.5 animate-spin" />}
                Save Changes
              </Button>
            </form>
          </CardContent>
        </Card>
      </div>
    </div>
  );
}
