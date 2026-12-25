"""Decimal-safe LLM token pricing utilities (Phase 3.1).

No speculative provider prices are hardcoded here. Supply verified rates
explicitly via ``ModelPricing`` / ``PricingTable``. Unknown pricing always
returns ``None`` — never silently zero.
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal, ROUND_HALF_UP

from app.providers.base import UsageMetrics

_ONE_MILLION = Decimal("1000000")
# Matches PostgreSQL Numeric(12, 8) precision in usage_records.estimated_cost_usd
_USD_QUANT = Decimal("0.00000001")


def _to_nonneg_decimal(value: Decimal | int | str, field_name: str) -> Decimal:
    dec = value if isinstance(value, Decimal) else Decimal(str(value))
    if not dec.is_finite() or dec < Decimal("0"):
        raise ValueError(f"{field_name} must be a finite non-negative Decimal.")
    return dec


@dataclass(frozen=True)
class ModelPricing:
    """Explicit per-1M-token pricing rates in USD (or declared currency)."""

    input_per_million: Decimal
    output_per_million: Decimal
    cached_input_per_million: Decimal | None = None
    currency: str = "USD"

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "input_per_million",
            _to_nonneg_decimal(self.input_per_million, "input_per_million"),
        )
        object.__setattr__(
            self,
            "output_per_million",
            _to_nonneg_decimal(self.output_per_million, "output_per_million"),
        )
        if self.cached_input_per_million is not None:
            object.__setattr__(
                self,
                "cached_input_per_million",
                _to_nonneg_decimal(
                    self.cached_input_per_million, "cached_input_per_million"
                ),
            )


class PricingTable:
    """Registry mapping ``(provider_id, model_id)`` to explicit ``ModelPricing``."""

    def __init__(
        self,
        rates: dict[tuple[str, str], ModelPricing] | None = None,
    ) -> None:
        self._rates: dict[tuple[str, str], ModelPricing] = {}
        if rates:
            for (provider_id, model_id), pricing in rates.items():
                self.register(provider_id, model_id, pricing)

    def register(
        self, provider_id: str, model_id: str, pricing: ModelPricing
    ) -> None:
        self._rates[(provider_id.strip().lower(), model_id.strip())] = pricing

    def get(self, provider_id: str, model_id: str) -> ModelPricing | None:
        return self._rates.get((provider_id.strip().lower(), model_id.strip()))

    def estimate_cost(
        self,
        provider_id: str,
        model_id: str,
        usage: UsageMetrics | None,
    ) -> Decimal | None:
        return estimate_cost_usd(usage, self.get(provider_id, model_id))


def estimate_cost_usd(
    usage: UsageMetrics | None,
    pricing: ModelPricing | None,
) -> Decimal | None:
    """Calculates estimated cost using ``Decimal`` arithmetic.

    Returns ``None`` when pricing or usage is unavailable (never silently ``0.0``).
    When ``cached_input_per_million`` is supplied, cached prompt tokens are billed
    at the discounted rate and clamped so they never exceed ``prompt_tokens``.
    """
    if usage is None or pricing is None:
        return None
    if pricing.currency.strip().upper() != "USD":
        raise ValueError(
            f"Unsupported pricing currency '{pricing.currency}'; estimate_cost_usd requires 'USD'."
        )
    if usage.prompt_tokens < 0 or usage.completion_tokens < 0 or usage.cached_tokens < 0:
        return None

    prompt_tokens = Decimal(usage.prompt_tokens)
    completion_tokens = Decimal(usage.completion_tokens)

    if pricing.cached_input_per_million is not None and usage.cached_tokens > 0:
        billable_cached = Decimal(min(usage.cached_tokens, usage.prompt_tokens))
        billable_uncached = prompt_tokens - billable_cached
        input_cost = (
            billable_uncached * pricing.input_per_million
            + billable_cached * pricing.cached_input_per_million
        ) / _ONE_MILLION
    else:
        input_cost = (prompt_tokens * pricing.input_per_million) / _ONE_MILLION

    output_cost = (completion_tokens * pricing.output_per_million) / _ONE_MILLION
    return (input_cost + output_cost).quantize(_USD_QUANT, rounding=ROUND_HALF_UP)
