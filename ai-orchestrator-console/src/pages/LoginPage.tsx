import { useState, type FormEvent } from "react";
import { useLocation, useNavigate } from "react-router-dom";
import { KeyRound, Loader2, LogIn, ShieldCheck } from "lucide-react";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { useAuth } from "@/components/auth/AuthContext";

export default function LoginPage() {
  const navigate = useNavigate();
  const location = useLocation();
  const routeState = (location.state as { from?: string; expired?: boolean; authUnavailable?: boolean } | null) ?? null;
  const redirectTo = routeState?.from && routeState.from !== "/login" ? routeState.from : "/dashboard";
  const { login, registerWithInvite, clearSessionExpired } = useAuth();
  const [mode, setMode] = useState<"login" | "invite">("login");
  const [email, setEmail] = useState("");
  const [password, setPassword] = useState("");
  const [displayName, setDisplayName] = useState("");
  const [inviteToken, setInviteToken] = useState("");
  const [error, setError] = useState<string | null>(null);
  const [submitting, setSubmitting] = useState(false);

  const handleSubmit = async (e: FormEvent) => {
    e.preventDefault();
    setError(null);
    setSubmitting(true);
    try {
      if (mode === "login") {
        await login(email.trim(), password);
      } else {
        await registerWithInvite({
          token: inviteToken.trim(),
          email: email.trim(),
          display_name: displayName.trim(),
          password,
        });
      }
      clearSessionExpired();
      navigate(redirectTo, { replace: true });
    } catch (err) {
      setError(err instanceof Error ? err.message : "Authentication failed.");
    } finally {
      setSubmitting(false);
    }
  };

  return (
    <div className="flex h-full w-full items-center justify-center bg-zinc-950 p-6 text-zinc-100">
      <Card className="w-full max-w-md border-zinc-800 bg-zinc-900/60 shadow-2xl">
        <CardHeader className="space-y-2 border-b border-zinc-800/80 pb-4">
          <CardTitle className="flex items-center gap-2 text-lg font-semibold text-zinc-100">
            <ShieldCheck className="h-5 w-5 text-emerald-400" />
            {mode === "login" ? "Sign In" : "Accept Invitation"}
          </CardTitle>
          <p className="text-xs text-zinc-500">
            {mode === "login"
              ? "Authenticate using an opaque HttpOnly server-side session."
              : "Invite-only onboarding. Public self-registration is disabled."}
          </p>
        </CardHeader>
        <CardContent className="pt-5">
          {routeState?.expired && (
            <div
              role="status"
              className="mb-4 rounded-md border border-amber-500/30 bg-amber-500/10 px-3 py-2 text-xs text-amber-300"
            >
              Your session has expired. Please sign in again to continue.
            </div>
          )}
          {routeState?.authUnavailable && (
            <div
              role="status"
              className="mb-4 rounded-md border border-zinc-700 bg-zinc-900 px-3 py-2 text-xs text-zinc-400"
            >
              Authentication backend is currently unavailable (PostgreSQL V2 store may be disabled in local dev).
            </div>
          )}
          <div className="mb-4 flex gap-2">
            <Button
              type="button"
              variant={mode === "login" ? "default" : "outline"}
              size="sm"
              className="flex-1"
              onClick={() => {
                setMode("login");
                setError(null);
              }}
            >
              <LogIn className="mr-1.5 h-3.5 w-3.5" />
              Login
            </Button>
            <Button
              type="button"
              variant={mode === "invite" ? "default" : "outline"}
              size="sm"
              className="flex-1"
              onClick={() => {
                setMode("invite");
                setError(null);
              }}
            >
              <KeyRound className="mr-1.5 h-3.5 w-3.5" />
              Use Invite
            </Button>
          </div>

          <form onSubmit={(e) => void handleSubmit(e)} className="space-y-3">
            {mode === "invite" && (
              <>
                <div className="space-y-1">
                  <label htmlFor="invite-token" className="text-xs text-zinc-400">
                    Invitation Token
                  </label>
                  <Input
                    id="invite-token"
                    type="password"
                    required
                    value={inviteToken}
                    onChange={(e) => setInviteToken(e.target.value)}
                    placeholder="Paste single-use invite token"
                    className="border-zinc-700 bg-zinc-950 text-zinc-100"
                    autoComplete="off"
                  />
                </div>
                <div className="space-y-1">
                  <label htmlFor="display-name" className="text-xs text-zinc-400">
                    Display Name
                  </label>
                  <Input
                    id="display-name"
                    type="text"
                    required
                    value={displayName}
                    onChange={(e) => setDisplayName(e.target.value)}
                    placeholder="Your name"
                    className="border-zinc-700 bg-zinc-950 text-zinc-100"
                  />
                </div>
              </>
            )}

            <div className="space-y-1">
              <label htmlFor="auth-email" className="text-xs text-zinc-400">
                Email
              </label>
              <Input
                id="auth-email"
                type="email"
                required
                value={email}
                onChange={(e) => setEmail(e.target.value)}
                placeholder="you@example.com"
                className="border-zinc-700 bg-zinc-950 text-zinc-100"
                autoComplete="email"
              />
            </div>

            <div className="space-y-1">
              <label htmlFor="auth-password" className="text-xs text-zinc-400">
                Password {mode === "invite" ? "(min 12 chars)" : ""}
              </label>
              <Input
                id="auth-password"
                type="password"
                required
                minLength={mode === "invite" ? 12 : 1}
                value={password}
                onChange={(e) => setPassword(e.target.value)}
                className="border-zinc-700 bg-zinc-950 text-zinc-100"
                autoComplete={mode === "login" ? "current-password" : "new-password"}
              />
            </div>

            {error && (
              <div
                role="alert"
                className="rounded-md border border-rose-500/30 bg-rose-500/10 px-3 py-2 text-xs text-rose-300"
              >
                {error}
              </div>
            )}

            <Button type="submit" disabled={submitting} className="w-full">
              {submitting && <Loader2 className="mr-2 h-4 w-4 animate-spin" />}
              {mode === "login" ? "Sign In" : "Create Account"}
            </Button>
          </form>
        </CardContent>
      </Card>
    </div>
  );
}
