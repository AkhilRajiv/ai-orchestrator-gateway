"""FastAPI routers for Phase 2 authentication, invitations, memberships, profile, and API keys."""

from __future__ import annotations

from typing import Any
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, Request, Response

from app.auth.context import ALL_SCOPES, TenantContext
from app.auth.dependencies import (
    enforce_login_rate_limit,
    get_auth_bundle,
    get_tenant_context,
    require_platform_admin,
    verify_request_origin,
)
from app.auth.schemas import (
    AcceptInviteRequest,
    ApiKeyCreatedResponse,
    ApiKeyCreateRequest,
    ApiKeyResponse,
    AuthMeResponse,
    InviteCreatedResponse,
    InviteCreateRequest,
    InviteResponse,
    LoginRequest,
    MemberResponse,
    MemberRoleUpdateRequest,
    ProfileResponse,
    ProfileUpdateRequest,
)
from app.auth.security import cookie_security_flags
from app.auth.service import (
    AuthError,
    accept_invite,
    create_api_key,
    create_invite,
    get_api_key,
    get_profile,
    issue_session_csrf_token,
    list_api_keys,
    list_invites,
    list_members,
    login_user,
    remove_member,
    revoke_api_key,
    revoke_invite,
    revoke_session,
    update_member_role,
    update_profile,
)
from app.config import settings
from app.db.session import get_db_session

router = APIRouter(prefix=settings.API_V1_STR, tags=["auth-and-tenancy"])

_deps: dict[str, Any] = {"redis_client": None}


def configure_auth_dependencies(*, redis_client: Any) -> None:
    _deps["redis_client"] = redis_client


def _set_no_store(response: Response) -> None:
    response.headers["Cache-Control"] = "no-store"
    response.headers["Pragma"] = "no-cache"


def _set_session_cookie(response: Response, raw_session_token: str) -> None:
    _set_no_store(response)
    response.set_cookie(
        key=settings.SESSION_COOKIE_NAME,
        value=raw_session_token,
        max_age=settings.SESSION_IDLE_TTL_HOURS * 3600,
        **cookie_security_flags(),
    )


def _clear_session_cookie(response: Response) -> None:
    flags = cookie_security_flags()
    response.delete_cookie(
        key=settings.SESSION_COOKIE_NAME,
        path=flags["path"],
        samesite=flags["samesite"],
        secure=flags["secure"],
        httponly=flags["httponly"],
    )


def _key_to_response(row: Any) -> ApiKeyResponse:
    return ApiKeyResponse(
        id=row.id,
        tenant_id=row.tenant_id,
        label=row.label,
        key_prefix=row.key_prefix,
        scopes=list(row.scopes or []),
        rpm_override=row.rpm_override,
        expires_at=row.expires_at,
        last_used_at=row.last_used_at,
        revoked_at=row.revoked_at,
        created_at=row.created_at,
    )


def _invite_to_response(row: Any) -> InviteResponse:
    return InviteResponse(
        id=row.id,
        tenant_id=row.tenant_id,
        role=row.role,
        email_hint=row.email_hint,
        grant_platform_admin=bool(row.grant_platform_admin),
        expires_at=row.expires_at,
        used_at=row.used_at,
        revoked_at=row.revoked_at,
        created_at=row.created_at,
    )


# --- Authentication ---

@router.post("/auth/accept-invite", response_model=AuthMeResponse, status_code=201)
async def accept_invite_endpoint(
    body: AcceptInviteRequest,
    request: Request,
    response: Response,
    db: Any = Depends(get_db_session),
):
    verify_request_origin(request, required=(settings.APP_ENV in ("staging", "production")))
    await enforce_login_rate_limit(request, _deps["redis_client"])
    client_ip = request.client.host if request.client is not None else None
    try:
        res = await accept_invite(
            db,
            token=body.token,
            email=body.email,
            display_name=body.display_name,
            password=body.password,
            user_agent=request.headers.get("user-agent"),
            client_ip=client_ip,
            trace_id=getattr(request.state, "trace_id", ""),
        )
    except AuthError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.detail) from exc

    _set_session_cookie(response, res["raw_session_token"])
    user, tenant = res["user"], res["tenant"]
    scopes = sorted(ALL_SCOPES if user.is_platform_admin else (ALL_SCOPES - {"admin:read", "admin:write"}))
    return AuthMeResponse(
        user_id=user.id,
        email=user.email,
        display_name=user.display_name,
        is_platform_admin=bool(user.is_platform_admin),
        tenant_id=tenant.id,
        tenant_name=tenant.name,
        tenant_slug=tenant.slug,
        tenant_type=tenant.tenant_type,
        role=res["role"],
        auth_type="session",
        scopes=scopes,
        csrf_token=res["raw_csrf_token"],
    )


@router.post("/auth/login", response_model=AuthMeResponse)
async def login_endpoint(
    body: LoginRequest,
    request: Request,
    response: Response,
    db: Any = Depends(get_db_session),
):
    verify_request_origin(request, required=(settings.APP_ENV in ("staging", "production")))
    await enforce_login_rate_limit(request, _deps["redis_client"])
    client_ip = request.client.host if request.client is not None else None
    prior_cookie = request.cookies.get(settings.SESSION_COOKIE_NAME)
    try:
        res = await login_user(
            db,
            email=body.email,
            password=body.password,
            prior_session_token=prior_cookie,
            user_agent=request.headers.get("user-agent"),
            client_ip=client_ip,
            trace_id=getattr(request.state, "trace_id", ""),
        )
    except AuthError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.detail) from exc

    _set_session_cookie(response, res["raw_session_token"])
    user, tenant = res["user"], res["tenant"]
    scopes = sorted(ALL_SCOPES if user.is_platform_admin else (ALL_SCOPES - {"admin:read", "admin:write"}))
    return AuthMeResponse(
        user_id=user.id,
        email=user.email,
        display_name=user.display_name,
        is_platform_admin=bool(user.is_platform_admin),
        tenant_id=tenant.id,
        tenant_name=tenant.name,
        tenant_slug=tenant.slug,
        tenant_type=tenant.tenant_type,
        role=res["role"],
        auth_type="session",
        scopes=scopes,
        csrf_token=res["raw_csrf_token"],
    )


@router.post("/auth/logout", status_code=204)
async def logout_endpoint(
    ctx: TenantContext = Depends(get_tenant_context),
    db: Any = Depends(get_db_session),
):
    await revoke_session(db, ctx=ctx)
    out = Response(status_code=204)
    _set_no_store(out)
    _clear_session_cookie(out)
    return out


@router.get("/auth/me", response_model=AuthMeResponse)
async def auth_me_endpoint(
    response: Response,
    bundle: tuple[TenantContext, Any, Any] = Depends(get_auth_bundle),
    db: Any = Depends(get_db_session),
):
    ctx, user, tenant = bundle
    _set_no_store(response)
    try:
        csrf_token = await issue_session_csrf_token(db, ctx=ctx) if ctx.auth_type == "session" else None
    except AuthError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.detail) from exc
    return AuthMeResponse(
        user_id=ctx.user_id,
        email=user.email if user is not None else "",
        display_name=user.display_name if user is not None else "API Key Client",
        is_platform_admin=ctx.is_platform_admin,
        tenant_id=tenant.id,
        tenant_name=tenant.name,
        tenant_slug=tenant.slug,
        tenant_type=tenant.tenant_type,
        role=ctx.role,
        auth_type=ctx.auth_type,
        scopes=sorted(ctx.scopes),
        csrf_token=csrf_token,
    )


# --- User Profile ---

@router.get("/profile", response_model=ProfileResponse)
async def get_profile_endpoint(
    response: Response,
    ctx: TenantContext = Depends(get_tenant_context),
    db: Any = Depends(get_db_session),
):
    _set_no_store(response)
    try:
        user = await get_profile(db, ctx=ctx)
    except AuthError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.detail) from exc
    return ProfileResponse(
        user_id=user.id,
        email=user.email,
        display_name=user.display_name,
        status=user.status,
        is_platform_admin=bool(user.is_platform_admin),
        created_at=user.created_at,
    )


@router.patch("/profile", response_model=ProfileResponse)
async def update_profile_endpoint(
    body: ProfileUpdateRequest,
    ctx: TenantContext = Depends(get_tenant_context),
    db: Any = Depends(get_db_session),
):
    try:
        user = await update_profile(db, ctx=ctx, display_name=body.display_name)
    except AuthError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.detail) from exc
    return ProfileResponse(
        user_id=user.id,
        email=user.email,
        display_name=user.display_name,
        status=user.status,
        is_platform_admin=bool(user.is_platform_admin),
        created_at=user.created_at,
    )


# --- Invitations ---

@router.post("/invites", response_model=InviteCreatedResponse, status_code=201)
async def create_invite_endpoint(
    body: InviteCreateRequest,
    response: Response,
    ctx: TenantContext = Depends(get_tenant_context),
    db: Any = Depends(get_db_session),
):
    _set_no_store(response)
    try:
        invite, raw_token = await create_invite(
            db,
            ctx=ctx,
            email_hint=body.email_hint,
            role=body.role,
            join_current_tenant=body.join_current_tenant,
            expires_in_hours=body.expires_in_hours,
            grant_platform_admin=body.grant_platform_admin,
        )
    except AuthError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.detail) from exc
    return InviteCreatedResponse(**_invite_to_response(invite).model_dump(), token=raw_token)


@router.post("/admin/invites", response_model=InviteCreatedResponse, status_code=201)
async def admin_create_invite_endpoint(
    body: InviteCreateRequest,
    response: Response,
    ctx: TenantContext = Depends(require_platform_admin),
    db: Any = Depends(get_db_session),
):
    return await create_invite_endpoint(body=body, response=response, ctx=ctx, db=db)


@router.get("/invites", response_model=list[InviteResponse])
async def list_invites_endpoint(
    ctx: TenantContext = Depends(get_tenant_context),
    db: Any = Depends(get_db_session),
):
    try:
        rows = await list_invites(db, ctx=ctx)
    except AuthError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.detail) from exc
    return [_invite_to_response(r) for r in rows]


@router.delete("/invites/{invite_id}", response_model=InviteResponse)
async def revoke_invite_endpoint(
    invite_id: UUID,
    ctx: TenantContext = Depends(get_tenant_context),
    db: Any = Depends(get_db_session),
):
    try:
        row = await revoke_invite(db, ctx=ctx, invite_id=invite_id)
    except AuthError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.detail) from exc
    return _invite_to_response(row)


# --- Tenant Memberships ---

@router.get("/tenants/current/members", response_model=list[MemberResponse])
async def list_members_endpoint(
    ctx: TenantContext = Depends(get_tenant_context),
    db: Any = Depends(get_db_session),
):
    try:
        rows = await list_members(db, ctx=ctx)
    except AuthError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.detail) from exc
    return [
        MemberResponse(
            id=m.id,
            user_id=u.id,
            email=u.email,
            display_name=u.display_name,
            role=m.role,
            status=m.status,
            created_at=m.created_at,
        )
        for m, u in rows
    ]


@router.patch("/tenants/current/members/{member_id}", response_model=MemberResponse)
async def update_member_role_endpoint(
    member_id: UUID,
    body: MemberRoleUpdateRequest,
    ctx: TenantContext = Depends(get_tenant_context),
    db: Any = Depends(get_db_session),
):
    try:
        m, u = await update_member_role(db, ctx=ctx, member_id=member_id, new_role=body.role)
    except AuthError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.detail) from exc
    return MemberResponse(
        id=m.id,
        user_id=u.id,
        email=u.email,
        display_name=u.display_name,
        role=m.role,
        status=m.status,
        created_at=m.created_at,
    )


@router.delete("/tenants/current/members/{member_id}", status_code=204)
async def remove_member_endpoint(
    member_id: UUID,
    ctx: TenantContext = Depends(get_tenant_context),
    db: Any = Depends(get_db_session),
):
    try:
        await remove_member(db, ctx=ctx, member_id=member_id)
    except AuthError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.detail) from exc
    return Response(status_code=204)


# --- Scoped API Keys ---

@router.post("/keys", response_model=ApiKeyCreatedResponse, status_code=201)
async def create_api_key_endpoint(
    body: ApiKeyCreateRequest,
    response: Response,
    ctx: TenantContext = Depends(get_tenant_context),
    db: Any = Depends(get_db_session),
):
    _set_no_store(response)
    try:
        row, raw_key = await create_api_key(
            db,
            ctx=ctx,
            label=body.label,
            scopes=body.scopes,
            expires_in_days=body.expires_in_days,
            rpm_override=body.rpm_override,
        )
    except AuthError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.detail) from exc
    return ApiKeyCreatedResponse(**_key_to_response(row).model_dump(), api_key=raw_key)


@router.get("/keys", response_model=list[ApiKeyResponse])
async def list_api_keys_endpoint(
    ctx: TenantContext = Depends(get_tenant_context),
    db: Any = Depends(get_db_session),
):
    try:
        rows = await list_api_keys(db, ctx=ctx)
    except AuthError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.detail) from exc
    return [_key_to_response(r) for r in rows]


@router.get("/keys/{key_id}", response_model=ApiKeyResponse)
async def get_api_key_endpoint(
    key_id: UUID,
    ctx: TenantContext = Depends(get_tenant_context),
    db: Any = Depends(get_db_session),
):
    try:
        row = await get_api_key(db, ctx=ctx, key_id=key_id)
    except AuthError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.detail) from exc
    return _key_to_response(row)


@router.delete("/keys/{key_id}", response_model=ApiKeyResponse)
async def revoke_api_key_endpoint(
    key_id: UUID,
    ctx: TenantContext = Depends(get_tenant_context),
    db: Any = Depends(get_db_session),
):
    try:
        row = await revoke_api_key(db, ctx=ctx, key_id=key_id)
    except AuthError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.detail) from exc
    return _key_to_response(row)
