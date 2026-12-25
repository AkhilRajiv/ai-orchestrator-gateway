"""Lifecycle-managed ProviderRegistry (Phase 3.3).

Does NOT instantiate live providers on module import and never exposes credentials.
"""

from __future__ import annotations

import re
from typing import Any

from app.providers.base import LLMProvider

_PROVIDER_ID_PATTERN = re.compile(r"^[a-z0-9][a-z0-9_-]{0,47}$")


class ProviderRegistry:
    """Registers, retrieves, lists, and gracefully closes ``LLMProvider`` instances."""

    def __init__(self) -> None:
        self._providers: dict[str, LLMProvider] = {}

    def register(self, provider: LLMProvider) -> None:
        raw_pid = getattr(provider, "provider_id", None)
        if not isinstance(raw_pid, str) or not raw_pid:
            raise ValueError("Provider must define a non-empty provider_id.")
        if raw_pid != raw_pid.strip() or raw_pid != raw_pid.lower():
            raise ValueError(
                f"provider_id '{raw_pid}' must be normalized lowercase without surrounding whitespace."
            )
        if not _PROVIDER_ID_PATTERN.match(raw_pid):
            raise ValueError(
                f"provider_id '{raw_pid}' must match ^[a-z0-9][a-z0-9_-]{{0,47}}$."
            )
        if raw_pid in self._providers:
            raise ValueError(f"Provider '{raw_pid}' is already registered.")
        self._providers[raw_pid] = provider

    def get(self, provider_id: str) -> LLMProvider | None:
        return self._providers.get((provider_id or "").strip().lower())

    def require(self, provider_id: str) -> LLMProvider:
        provider = self.get(provider_id)
        if provider is None:
            raise KeyError(f"Provider '{provider_id}' is not registered.")
        return provider

    def list_provider_ids(self) -> list[str]:
        return sorted(self._providers.keys())

    def list_providers(self) -> list[LLMProvider]:
        return [self._providers[pid] for pid in sorted(self._providers.keys())]

    def describe_providers(self) -> list[dict[str, Any]]:
        """Returns non-secret metadata for registered providers."""
        return [
            {
                "provider_id": pid,
                "provider_type": type(self._providers[pid]).__name__,
            }
            for pid in sorted(self._providers.keys())
        ]

    async def remove(self, provider_id: str, *, close: bool = True) -> bool:
        pid = (provider_id or "").strip().lower()
        provider = self._providers.pop(pid, None)
        if provider is None:
            return False
        if close:
            await provider.close()
        return True

    async def close_all(self) -> None:
        errors: list[Exception] = []
        for pid in list(self._providers.keys()):
            provider = self._providers.pop(pid)
            try:
                await provider.close()
            except Exception as exc:
                errors.append(exc)
        if errors:
            raise errors[0]

    def __len__(self) -> int:
        return len(self._providers)

    def __contains__(self, provider_id: object) -> bool:
        if not isinstance(provider_id, str):
            return False
        return provider_id.strip().lower() in self._providers
