"""Centralized TenantContext, RBAC permission definitions, and cross-store isolation helpers."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Any, Literal
from uuid import UUID

Role = Literal["owner", "admin", "member"]
AuthType = Literal["session", "api_key"]


class Permission(str, Enum):
    CHAT_INVOKE = "chat:invoke"
    MODELS_READ = "models:read"
    CONVERSATIONS_RW = "conversations:rw"
    USAGE_READ = "usage:read"
    PROFILE_RW = "profile:rw"
    INVITE_MANAGE = "invite:manage"
    MEMBER_READ = "member:read"
    MEMBER_MANAGE = "member:manage"
    KEY_MANAGE = "key:manage"
    TENANT_SETTINGS = "tenant:settings"
    PLATFORM_ADMIN = "platform:admin"


# Valid API-key scopes (least-privilege allowlist)
ALL_SCOPES: frozenset[str] = frozenset({
    "chat:invoke",
    "models:read",
    "conversations:rw",
    "usage:read",
    "keys:manage",
    "members:read",
    "members:manage",
    "invites:manage",
    "admin:read",
    "admin:write",
})

# Default scopes assigned to an authenticated browser session based on tenant role
ROLE_PERMISSIONS: dict[str, frozenset[Permission]] = {
    "owner": frozenset({
        Permission.CHAT_INVOKE,
        Permission.MODELS_READ,
        Permission.CONVERSATIONS_RW,
        Permission.USAGE_READ,
        Permission.PROFILE_RW,
        Permission.INVITE_MANAGE,
        Permission.MEMBER_READ,
        Permission.MEMBER_MANAGE,
        Permission.KEY_MANAGE,
        Permission.TENANT_SETTINGS,
    }),
    "admin": frozenset({
        Permission.CHAT_INVOKE,
        Permission.MODELS_READ,
        Permission.CONVERSATIONS_RW,
        Permission.USAGE_READ,
        Permission.PROFILE_RW,
        Permission.INVITE_MANAGE,
        Permission.MEMBER_READ,
        Permission.MEMBER_MANAGE,
        Permission.KEY_MANAGE,
    }),
    "member": frozenset({
        Permission.CHAT_INVOKE,
        Permission.MODELS_READ,
        Permission.CONVERSATIONS_RW,
        Permission.USAGE_READ,
        Permission.PROFILE_RW,
        Permission.MEMBER_READ,
    }),
}

PERMISSION_REQUIRED_SCOPES: dict[Permission, frozenset[str]] = {
    Permission.CHAT_INVOKE: frozenset({"chat:invoke"}),
    Permission.MODELS_READ: frozenset({"models:read"}),
    Permission.CONVERSATIONS_RW: frozenset({"conversations:rw"}),
    Permission.USAGE_READ: frozenset({"usage:read"}),
    Permission.MEMBER_READ: frozenset({"members:read", "members:manage"}),
    Permission.MEMBER_MANAGE: frozenset({"members:manage"}),
    Permission.INVITE_MANAGE: frozenset({"invites:manage"}),
    Permission.KEY_MANAGE: frozenset({"keys:manage"}),
    Permission.PLATFORM_ADMIN: frozenset({"admin:read", "admin:write"}),
}


@dataclass(frozen=True)
class TenantContext:
    """Immutable authenticated principal & tenant ownership boundary.

    Always resolved server-side from PostgreSQL membership/session or hashed API key.
    NEVER populated from untrusted client-supplied ``tenant_id``/``user_id``/``role`` fields.
    """

    user_id: UUID
    tenant_id: UUID
    role: Role
    is_platform_admin: bool
    auth_type: AuthType
    scopes: frozenset[str]
    api_key_id: UUID | None = None
    session_id: UUID | None = None
    request_id: str = ""
    trace_id: str = ""


def has_scope(ctx: TenantContext, required_scope: str) -> bool:
    return required_scope in ctx.scopes


def has_permission(ctx: TenantContext, perm: Permission) -> bool:
    """Checks both RBAC role permissions and API-key scopes (if auth_type == api_key)."""
    if perm == Permission.PLATFORM_ADMIN:
        if ctx.auth_type == "api_key":
            return bool(ctx.is_platform_admin and ({"admin:read", "admin:write"} & ctx.scopes))
        return bool(ctx.is_platform_admin)

    role_perms = ROLE_PERMISSIONS.get(ctx.role, frozenset())
    if perm not in role_perms:
        return False

    if ctx.auth_type == "api_key":
        allowed_scopes = PERMISSION_REQUIRED_SCOPES.get(perm, frozenset())
        return bool(allowed_scopes and (allowed_scopes & ctx.scopes))

    return True


def can_manage_target_role(actor_role: str, target_current_role: str, target_new_role: str | None = None) -> bool:
    """Centralized hierarchy check preventing privilege escalation or non-owner tampering with owners."""
    if actor_role == "owner":
        return True
    if actor_role == "admin":
        # Admins cannot modify/remove owners and cannot promote anyone to owner
        if target_current_role == "owner":
            return False
        if target_new_role == "owner":
            return False
        return True
    return False


# --- Cross-store tenant isolation key & filter builders ---

def redis_rate_limit_key(tenant_id: UUID | str, api_key_id: UUID | str | None = None) -> str:
    """Tenant-namespaced per-key/session Redis RPM rate-limit key."""
    key_part = str(api_key_id) if api_key_id is not None else "session"
    return f"rl:{tenant_id}:{key_part}:min"


def redis_tenant_rpm_key(tenant_id: UUID | str) -> str:
    """Tenant-wide Redis RPM key (cannot be bypassed by creating extra API keys)."""
    return f"rl:tenant:{tenant_id}:rpm:min"


def redis_tenant_tpm_key(tenant_id: UUID | str) -> str:
    """Tenant-wide Redis TPM token-budget key."""
    return f"rl:tenant:{tenant_id}:tpm:min"


def redis_login_rate_limit_key(client_ip: str) -> str:
    safe_ip = (client_ip or "unknown").strip().replace(" ", "_")[:64]
    return f"rl:auth_login:{safe_ip}:min"


def redis_session_key(tenant_id: UUID | str, conversation_id: UUID | str) -> str:
    """Tenant-namespaced Redis hot conversation-turn key (never cross-tenant)."""
    return f"sess_hot:{tenant_id}:{conversation_id}"


def qdrant_tenant_filter(tenant_id: UUID | str, user_id: UUID | str | None = None) -> dict[str, Any]:
    """Returns a Qdrant-compatible mandatory tenant filter spec (ADR-007)."""
    must: list[dict[str, Any]] = [
        {"key": "tenant_id", "match": {"value": str(tenant_id)}},
    ]
    if user_id is not None:
        must.append({"key": "user_id", "match": {"value": str(user_id)}})
    return {"must": must}
