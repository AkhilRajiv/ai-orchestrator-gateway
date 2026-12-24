import { API_BASE_URL } from "@/lib/api";

export interface AuthUser {
  user_id: string;
  email: string;
  display_name: string;
  is_platform_admin: boolean;
  tenant_id: string;
  tenant_name: string;
  tenant_slug: string;
  tenant_type: string;
  role: "owner" | "admin" | "member";
  auth_type: "session" | "api_key";
  scopes: string[];
  csrf_token?: string | null;
}

export interface ProfileData {
  user_id: string;
  email: string;
  display_name: string;
  status: string;
  is_platform_admin: boolean;
  created_at: string;
}

// Held ONLY in memory (never written to localStorage/sessionStorage).
let inMemoryCsrfToken: string | null = null;

export function setCsrfToken(token: string | null): void {
  inMemoryCsrfToken = token;
}

export function getCsrfToken(): string | null {
  return inMemoryCsrfToken;
}

async function parseError(resp: Response): Promise<string> {
  try {
    const data = (await resp.json()) as { detail?: string };
    if (data && typeof data.detail === "string") return data.detail;
  } catch {
    // ignore JSON parse failure
  }
  return `HTTP ${resp.status}`;
}

async function authFetch(path: string, init: RequestInit = {}): Promise<Response> {
  const method = (init.method || "GET").toUpperCase();
  const headers = new Headers(init.headers);
  if (init.body && !headers.has("Content-Type")) {
    headers.set("Content-Type", "application/json");
  }
  if (!["GET", "HEAD", "OPTIONS"].includes(method) && inMemoryCsrfToken) {
    headers.set("X-CSRF-Token", inMemoryCsrfToken);
  }
  return fetch(`${API_BASE_URL}${path}`, {
    ...init,
    headers,
    credentials: "include",
  });
}

export async function fetchCurrentSession(): Promise<AuthUser | null> {
  const resp = await authFetch("/api/v1/auth/me");
  if (resp.status === 401) {
    setCsrfToken(null);
    return null;
  }
  if (!resp.ok) {
    setCsrfToken(null);
    throw new Error(await parseError(resp));
  }
  const user = (await resp.json()) as AuthUser;
  setCsrfToken(user.csrf_token ?? null);
  return user;
}

export async function loginWithPassword(email: string, password: string): Promise<AuthUser> {
  const resp = await authFetch("/api/v1/auth/login", {
    method: "POST",
    body: JSON.stringify({ email, password }),
  });
  if (!resp.ok) {
    throw new Error(await parseError(resp));
  }
  const user = (await resp.json()) as AuthUser;
  setCsrfToken(user.csrf_token ?? null);
  return user;
}

export async function acceptInvite(payload: {
  token: string;
  email: string;
  display_name: string;
  password: string;
}): Promise<AuthUser> {
  const resp = await authFetch("/api/v1/auth/accept-invite", {
    method: "POST",
    body: JSON.stringify(payload),
  });
  if (!resp.ok) {
    throw new Error(await parseError(resp));
  }
  const user = (await resp.json()) as AuthUser;
  setCsrfToken(user.csrf_token ?? null);
  return user;
}

export async function logoutSession(): Promise<void> {
  const resp = await authFetch("/api/v1/auth/logout", { method: "POST" });
  setCsrfToken(null);
  if (!resp.ok && resp.status !== 401) {
    throw new Error(await parseError(resp));
  }
}

export async function fetchProfile(): Promise<ProfileData> {
  const resp = await authFetch("/api/v1/profile");
  if (!resp.ok) {
    throw new Error(await parseError(resp));
  }
  return (await resp.json()) as ProfileData;
}

export async function updateProfile(displayName: string): Promise<ProfileData> {
  const resp = await authFetch("/api/v1/profile", {
    method: "PATCH",
    body: JSON.stringify({ display_name: displayName }),
  });
  if (!resp.ok) {
    throw new Error(await parseError(resp));
  }
  return (await resp.json()) as ProfileData;
}
