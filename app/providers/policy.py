"""Deterministic, privacy-aware provider routing policy (Phase 3.3).

Decoupled from ``app/router.py`` until Phase 3.4 integration.
No automatic price- or latency-based routing is performed here.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from app.providers.base import (
    LLMProvider,
    ProviderCapabilities,
    ProviderError,
    ProviderErrorCode,
    ProviderHealth,
    is_pii_allowed_for_provider,
)
from app.providers.registry import ProviderRegistry


@dataclass(frozen=True)
class PolicyRequest:
    """Explicit routing requirements evaluated deterministically against the registry."""

    model: str
    preferred_provider_id: str | None = None
    fallback_provider_ids: tuple[str, ...] = ()
    has_pii: bool = False
    zdr_approved_by_policy: bool = False
    require_streaming: bool = False
    require_json_object: bool = False
    require_json_schema: bool = False
    require_tools: bool = False
    open_breaker_providers: frozenset[str] = frozenset()
    provider_health: dict[str, ProviderHealth] = field(default_factory=dict)


@dataclass(frozen=True)
class RejectionReason:
    provider_id: str
    reason: str


@dataclass(frozen=True)
class PolicyDecision:
    selected_provider_id: str | None
    ordered_candidates: tuple[str, ...]
    rejections: tuple[RejectionReason, ...]


def can_fallback_after_error(err: ProviderError, *, stream_started: bool = False) -> bool:
    """Returns True only when failover to the next eligible provider is safe.

    - Never falls back once streaming bytes have already been emitted to the client.
    - Never falls back on cancellation.
    - Delegates eligibility strictly to Phase 3.1 ``ProviderError.fallback_eligible``.
    """
    if stream_started:
        return False
    if err.code == ProviderErrorCode.CANCELLED:
        return False
    return bool(err.fallback_eligible)


def _check_capabilities(
    caps: ProviderCapabilities,
    req: PolicyRequest,
) -> str | None:
    if req.has_pii and not is_pii_allowed_for_provider(
        caps, zdr_approved_by_policy=req.zdr_approved_by_policy
    ):
        return "pii_privacy_denied"
    if req.require_streaming and not caps.supports_streaming:
        return "streaming_unsupported"
    if req.require_json_schema and not caps.supports_json_schema:
        return "json_schema_unsupported"
    if req.require_json_object and not caps.supports_json_object:
        return "json_object_unsupported"
    if req.require_tools and not caps.supports_tool_calling:
        return "tools_unsupported"
    if req.require_tools and req.require_json_schema and not caps.supports_tools_with_json_schema:
        return "tools_with_json_schema_unsupported"
    return None


def _ordered_unique_ids(req: PolicyRequest) -> list[str]:
    seen: set[str] = set()
    ordered: list[str] = []
    raw_list: list[str] = []
    if req.preferred_provider_id:
        raw_list.append(req.preferred_provider_id)
    raw_list.extend(req.fallback_provider_ids)
    for item in raw_list:
        pid = (item or "").strip().lower()
        if pid and pid not in seen:
            seen.add(pid)
            ordered.append(pid)
    return ordered


def select_provider_candidates(
    registry: ProviderRegistry,
    req: PolicyRequest,
) -> PolicyDecision:
    """Evaluates explicit preferred + ordered fallback candidates deterministically."""
    open_breakers = {p.strip().lower() for p in req.open_breaker_providers}
    eligible: list[str] = []
    rejections: list[RejectionReason] = []

    for pid in _ordered_unique_ids(req):
        provider: LLMProvider | None = registry.get(pid)
        if provider is None:
            rejections.append(RejectionReason(pid, "not_registered"))
            continue

        if pid in open_breakers:
            rejections.append(RejectionReason(pid, "circuit_breaker_open"))
            continue

        health = req.provider_health.get(pid)
        if health is not None and health.status == "unavailable":
            rejections.append(RejectionReason(pid, "provider_unavailable"))
            continue

        try:
            caps = provider.get_capabilities(req.model)
        except ProviderError as err:
            rejections.append(RejectionReason(pid, err.code.value))
            continue

        cap_reason = _check_capabilities(caps, req)
        if cap_reason is not None:
            rejections.append(RejectionReason(pid, cap_reason))
            continue

        eligible.append(pid)

    return PolicyDecision(
        selected_provider_id=eligible[0] if eligible else None,
        ordered_candidates=tuple(eligible),
        rejections=tuple(rejections),
    )
