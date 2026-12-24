"""Pydantic request/response schemas for Phase 2 auth, invites, tenants, RBAC, and API keys.

Security rule: NEVER expose password hashes, session hashes, CSRF hashes,
invite token hashes, or API-key hashes in any response schema.
"""

from __future__ import annotations

from datetime import datetime
from typing import Literal
from uuid import UUID

from pydantic import BaseModel, Field

RoleType = Literal["owner", "admin", "member"]


class LoginRequest(BaseModel):
    email: str = Field(..., min_length=3, max_length=320)
    password: str = Field(..., min_length=1, max_length=256)


class AcceptInviteRequest(BaseModel):
    token: str = Field(..., min_length=16, max_length=256)
    email: str = Field(..., min_length=3, max_length=320)
    display_name: str = Field(..., min_length=1, max_length=120)
    password: str = Field(..., min_length=12, max_length=256)


class AuthMeResponse(BaseModel):
    user_id: UUID
    email: str
    display_name: str
    is_platform_admin: bool
    tenant_id: UUID
    tenant_name: str
    tenant_slug: str
    tenant_type: str
    role: RoleType
    auth_type: Literal["session", "api_key"]
    scopes: list[str]
    csrf_token: str | None = None


class ProfileResponse(BaseModel):
    user_id: UUID
    email: str
    display_name: str
    status: str
    is_platform_admin: bool
    created_at: datetime


class ProfileUpdateRequest(BaseModel):
    display_name: str = Field(..., min_length=1, max_length=120)


class InviteCreateRequest(BaseModel):
    email_hint: str | None = Field(default=None, max_length=320)
    role: RoleType = Field(default="member")
    join_current_tenant: bool = Field(
        default=True,
        description="If true, invites user to caller's active tenant. If false (platform admin only), creates a new personal workspace only.",
    )
    expires_in_hours: int | None = Field(default=None, ge=1, le=24 * 30)
    grant_platform_admin: bool = Field(default=False)


class InviteResponse(BaseModel):
    id: UUID
    tenant_id: UUID | None
    role: RoleType
    email_hint: str | None
    grant_platform_admin: bool
    expires_at: datetime
    used_at: datetime | None
    revoked_at: datetime | None
    created_at: datetime


class InviteCreatedResponse(InviteResponse):
    token: str = Field(..., description="Shown once at creation; store securely.")


class MemberResponse(BaseModel):
    id: UUID
    user_id: UUID
    email: str
    display_name: str
    role: RoleType
    status: str
    created_at: datetime


class MemberRoleUpdateRequest(BaseModel):
    role: RoleType


class ApiKeyCreateRequest(BaseModel):
    label: str = Field(..., min_length=1, max_length=100)
    scopes: list[str] = Field(default_factory=lambda: ["chat:invoke", "models:read"])
    expires_in_days: int | None = Field(default=None, ge=1, le=3650)
    rpm_override: int | None = Field(default=None, ge=1, le=10000)


class ApiKeyResponse(BaseModel):
    id: UUID
    tenant_id: UUID
    label: str
    key_prefix: str
    scopes: list[str]
    rpm_override: int | None
    expires_at: datetime | None
    last_used_at: datetime | None
    revoked_at: datetime | None
    created_at: datetime


class ApiKeyCreatedResponse(ApiKeyResponse):
    api_key: str = Field(..., description="Raw API key returned ONCE at creation.")
