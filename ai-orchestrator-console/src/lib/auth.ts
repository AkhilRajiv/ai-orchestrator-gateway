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

export interface ApiKeyItem {
  id: string;
  tenant_id: string;
  label: string;
  key_prefix: string;
  scopes: string[];
  rpm_override: number | null;
  expires_at: string | null;
  last_used_at: string | null;
  revoked_at: string | null;
  created_at: string;
}

export interface ApiKeyCreated extends ApiKeyItem {
  api_key: string;
}

export const AVAILABLE_KEY_SCOPES = [
  "chat:invoke",
  "models:read",
  "conversations:rw",
  "usage:read",
  "keys:manage",
  "members:read",
  "members:manage",
  "invites:manage",
] as const;

export class ApiError extends Error {
  status: number;
  code?: string;

  constructor(message: string, status: number, code?: string) {
    super(message);
    this.name = "ApiError";
    this.status = status;
    this.code = code;
  }
}

// Held ONLY in memory (never written to localStorage/sessionStorage).
let inMemoryCsrfToken: string | null = null;
let onUnauthorizedHandler: (() => void) | null = null;

export function setCsrfToken(token: string | null): void {
  inMemoryCsrfToken = token;
}

export function getCsrfToken(): string | null {
  return inMemoryCsrfToken;
}

export function setOnUnauthorized(handler: (() => void) | null): void {
  onUnauthorizedHandler = handler;
}

export async function parseApiError(resp: Response): Promise<ApiError> {
  try {
    const data = (await resp.json()) as {
      detail?: string;
      error?: { message?: string; code?: string };
    };
    if (data?.error && typeof data.error.message === "string") {
      return new ApiError(data.error.message, resp.status, data.error.code);
    }
    if (data && typeof data.detail === "string") {
      return new ApiError(data.detail, resp.status);
    }
  } catch {
    // ignore JSON parse failure
  }
  return new ApiError(`HTTP ${resp.status}`, resp.status);
}

export async function authFetch(
  path: string,
  init: RequestInit = {},
  options: { notifyOn401?: boolean } = {}
): Promise<Response> {
  const method = (init.method || "GET").toUpperCase();
  const headers = new Headers(init.headers);
  if (init.body && !headers.has("Content-Type")) {
    headers.set("Content-Type", "application/json");
  }
  if (!["GET", "HEAD", "OPTIONS"].includes(method) && inMemoryCsrfToken) {
    headers.set("X-CSRF-Token", inMemoryCsrfToken);
  }
  const resp = await fetch(`${API_BASE_URL}${path}`, {
    ...init,
    headers,
    credentials: "include",
  });
  if (resp.status === 401 && options.notifyOn401 !== false) {
    setCsrfToken(null);
    onUnauthorizedHandler?.();
  }
  return resp;
}

export async function fetchCurrentSession(): Promise<AuthUser | null> {
  const resp = await authFetch("/api/v1/auth/me", {}, { notifyOn401: false });
  if (resp.status === 401) {
    setCsrfToken(null);
    return null;
  }
  if (!resp.ok) {
    setCsrfToken(null);
    throw await parseApiError(resp);
  }
  const user = (await resp.json()) as AuthUser;
  setCsrfToken(user.csrf_token ?? null);
  return user;
}

export async function loginWithPassword(email: string, password: string): Promise<AuthUser> {
  const resp = await authFetch(
    "/api/v1/auth/login",
    {
      method: "POST",
      body: JSON.stringify({ email, password }),
    },
    { notifyOn401: false }
  );
  if (!resp.ok) {
    throw await parseApiError(resp);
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
  const resp = await authFetch(
    "/api/v1/auth/accept-invite",
    {
      method: "POST",
      body: JSON.stringify(payload),
    },
    { notifyOn401: false }
  );
  if (!resp.ok) {
    throw await parseApiError(resp);
  }
  const user = (await resp.json()) as AuthUser;
  setCsrfToken(user.csrf_token ?? null);
  return user;
}

export async function logoutSession(): Promise<void> {
  const resp = await authFetch(
    "/api/v1/auth/logout",
    { method: "POST" },
    { notifyOn401: false }
  );
  setCsrfToken(null);
  if (!resp.ok && resp.status !== 401) {
    throw await parseApiError(resp);
  }
}

export async function fetchProfile(): Promise<ProfileData> {
  const resp = await authFetch("/api/v1/profile");
  if (!resp.ok) {
    throw await parseApiError(resp);
  }
  return (await resp.json()) as ProfileData;
}

export async function updateProfile(displayName: string): Promise<ProfileData> {
  const resp = await authFetch("/api/v1/profile", {
    method: "PATCH",
    body: JSON.stringify({ display_name: displayName }),
  });
  if (!resp.ok) {
    throw await parseApiError(resp);
  }
  return (await resp.json()) as ProfileData;
}

// --- Scoped API Keys (backend: /api/v1/keys) ---

export async function fetchApiKeys(): Promise<ApiKeyItem[]> {
  const resp = await authFetch("/api/v1/keys");
  if (!resp.ok) {
    throw await parseApiError(resp);
  }
  return (await resp.json()) as ApiKeyItem[];
}

export async function createApiKey(payload: {
  label: string;
  scopes: string[];
  expires_in_days?: number | null;
}): Promise<ApiKeyCreated> {
  const body: Record<string, unknown> = {
    label: payload.label,
    scopes: payload.scopes,
  };
  if (payload.expires_in_days !== undefined && payload.expires_in_days !== null) {
    body.expires_in_days = payload.expires_in_days;
  }
  const resp = await authFetch("/api/v1/keys", {
    method: "POST",
    body: JSON.stringify(body),
  });
  if (!resp.ok) {
    throw await parseApiError(resp);
  }
  return (await resp.json()) as ApiKeyCreated;
}

export async function revokeApiKey(keyId: string): Promise<ApiKeyItem> {
  const resp = await authFetch(`/api/v1/keys/${encodeURIComponent(keyId)}`, {
    method: "DELETE",
  });
  if (!resp.ok) {
    throw await parseApiError(resp);
  }
  return (await resp.json()) as ApiKeyItem;
}
