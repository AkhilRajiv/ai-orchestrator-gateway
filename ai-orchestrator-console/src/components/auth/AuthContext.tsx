import { createContext, useCallback, useContext, useEffect, useState, type ReactNode } from "react";
import {
  acceptInvite as apiAcceptInvite,
  fetchCurrentSession,
  loginWithPassword,
  logoutSession,
  setCsrfToken,
  setOnUnauthorized,
  type AuthUser,
} from "@/lib/auth";

interface AuthContextValue {
  user: AuthUser | null;
  loading: boolean;
  authUnavailable: boolean;
  sessionExpired: boolean;
  clearSessionExpired: () => void;
  refreshSession: () => Promise<void>;
  login: (email: string, password: string) => Promise<void>;
  registerWithInvite: (payload: {
    token: string;
    email: string;
    display_name: string;
    password: string;
  }) => Promise<void>;
  logout: () => Promise<void>;
}

const AuthContext = createContext<AuthContextValue | null>(null);

export function AuthProvider({ children }: { children: ReactNode }) {
  const [user, setUser] = useState<AuthUser | null>(null);
  const [loading, setLoading] = useState(true);
  const [authUnavailable, setAuthUnavailable] = useState(false);
  const [sessionExpired, setSessionExpired] = useState(false);

  const clearSessionExpired = useCallback(() => {
    setSessionExpired(false);
  }, []);

  useEffect(() => {
    setOnUnauthorized(() => {
      setUser(null);
      setSessionExpired(true);
    });
    return () => {
      setOnUnauthorized(null);
    };
  }, []);

  const refreshSession = useCallback(async () => {
    try {
      const current = await fetchCurrentSession();
      setUser(current);
      setAuthUnavailable(false);
      if (current) {
        setSessionExpired(false);
      }
    } catch {
      // Backend offline or PostgreSQL auth store not yet enabled in local dev
      setUser(null);
      setAuthUnavailable(true);
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    let cancelled = false;
    const run = async () => {
      try {
        const current = await fetchCurrentSession();
        if (cancelled) return;
        setUser(current);
        setAuthUnavailable(false);
      } catch {
        if (cancelled) return;
        setUser(null);
        setAuthUnavailable(true);
      } finally {
        if (!cancelled) setLoading(false);
      }
    };
    void run();
    return () => {
      cancelled = true;
    };
  }, []);

  const login = useCallback(async (email: string, password: string) => {
    const authed = await loginWithPassword(email, password);
    setUser(authed);
    setAuthUnavailable(false);
    setSessionExpired(false);
  }, []);

  const registerWithInvite = useCallback(
    async (payload: { token: string; email: string; display_name: string; password: string }) => {
      const authed = await apiAcceptInvite(payload);
      setUser(authed);
      setAuthUnavailable(false);
      setSessionExpired(false);
    },
    []
  );

  const logout = useCallback(async () => {
    try {
      await logoutSession();
    } finally {
      setCsrfToken(null);
      setUser(null);
      setSessionExpired(false);
    }
  }, []);

  return (
    <AuthContext.Provider
      value={{
        user,
        loading,
        authUnavailable,
        sessionExpired,
        clearSessionExpired,
        refreshSession,
        login,
        registerWithInvite,
        logout,
      }}
    >
      {children}
    </AuthContext.Provider>
  );
}

// eslint-disable-next-line react-refresh/only-export-components
export function useAuth(): AuthContextValue {
  const ctx = useContext(AuthContext);
  if (!ctx) {
    throw new Error("useAuth must be used inside AuthProvider");
  }
  return ctx;
}
