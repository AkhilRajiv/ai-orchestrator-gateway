"""Statistical aggregation and multi-dimensional trade-off analysis (Phase 3.5).

Strictly distinguishes missing data (``None``) from zero (``0``).
Never reduces provider comparisons to a single misleading composite score and
never declares a winner when sample evidence is insufficient.
"""

from __future__ import annotations

import math
from decimal import Decimal, ROUND_HALF_UP
from typing import Any

from app.benchmark.models import (
    CaseResult,
    CostStats,
    LatencyStats,
    ProviderSummary,
    ProviderTargetConfig,
    QualityStats,
    TokenStats,
    decimal_to_str,
)
from app.providers.base import ProviderErrorCode

_USD_QUANT = Decimal("0.00000001")


def compute_percentile(values: list[float], percentile: float) -> float | None:
    """Linear-interpolated percentile (0–100). Returns ``None`` if fewer than 2 samples for p95."""
    if not values:
        return None
    if not (0.0 <= percentile <= 100.0):
        raise ValueError("percentile must be in [0, 100].")
    sorted_vals = sorted(float(v) for v in values)
    n = len(sorted_vals)
    if n == 1:
        return round(sorted_vals[0], 2)
    rank = (percentile / 100.0) * (n - 1)
    lo = math.floor(rank)
    hi = math.ceil(rank)
    if lo == hi:
        return round(sorted_vals[lo], 2)
    frac = rank - lo
    interp = sorted_vals[lo] + frac * (sorted_vals[hi] - sorted_vals[lo])
    return round(interp, 2)


def summarize_latencies(values: list[float]) -> LatencyStats:
    """Computes mean, median, p95 (when ``count >= 2``), min, max. Missing -> ``None``."""
    clean = [float(v) for v in values if v is not None and math.isfinite(v) and v >= 0.0]
    n = len(clean)
    if n == 0:
        return LatencyStats(
            count=0,
            mean_ms=None,
            median_ms=None,
            p95_ms=None,
            min_ms=None,
            max_ms=None,
        )
    mean_val = round(sum(clean) / n, 2)
    median_val = compute_percentile(clean, 50.0)
    # Require >= 2 samples before reporting a meaningful p95 tail estimate.
    p95_val = compute_percentile(clean, 95.0) if n >= 2 else None
    return LatencyStats(
        count=n,
        mean_ms=mean_val,
        median_ms=median_val,
        p95_ms=p95_val,
        min_ms=round(min(clean), 2),
        max_ms=round(max(clean), 2),
    )


def _missing_capabilities(caps_dict: dict[str, Any]) -> tuple[str, ...]:
    missing: list[str] = []
    for key in (
        "supports_streaming",
        "supports_json_object",
        "supports_json_schema",
        "supports_tool_calling",
        "supports_tools_with_json_schema",
        "supports_usage_in_stream",
        "supports_system_role",
    ):
        if not caps_dict.get(key, False):
            missing.append(key)
    return tuple(missing)


def aggregate_provider_results(
    target: ProviderTargetConfig,
    results: list[CaseResult],
    *,
    result_kind: str | None = None,
) -> ProviderSummary:
    """Aggregates raw normalized ``CaseResult`` items for one provider/model pair."""
    if result_kind is None:
        if target.adapter_type == "mock":
            result_kind = "mock_fixture"
        elif target.adapter_type == "local_inprocess":
            result_kind = "local_model"
        else:
            result_kind = "live_provider"
    is_mock = result_kind == "mock_fixture"
    total = len(results)
    successes = [r for r in results if r.status == "success"]
    failures = [r for r in results if r.status == "error"]
    skipped = [r for r in results if r.status == "skipped"]
    attempted = len(successes) + len(failures)

    error_counts: dict[str, int] = {}
    for r in failures:
        code = r.error_code or "unknown"
        error_counts[code] = error_counts.get(code, 0) + 1

    timeout_count = error_counts.get(ProviderErrorCode.TIMEOUT.value, 0)
    rate_limit_count = error_counts.get(ProviderErrorCode.RATE_LIMITED.value, 0)

    latency_vals = [r.total_latency_ms for r in successes if r.total_latency_ms is not None]
    ttft_vals = [r.ttft_ms for r in successes if r.ttft_ms is not None]
    tps_vals = [r.tokens_per_second for r in successes if r.tokens_per_second is not None]

    # Tokens: distinguish reported vs estimated vs missing
    reported_cnt = sum(1 for r in successes if r.usage_source == "reported")
    estimated_cnt = sum(1 for r in successes if r.usage_source == "estimated")
    missing_cnt = sum(1 for r in successes if r.usage_source == "missing")

    prompt_vals = [r.prompt_tokens for r in successes if r.prompt_tokens is not None]
    comp_vals = [r.completion_tokens for r in successes if r.completion_tokens is not None]
    cached_vals = [r.cached_tokens for r in successes if r.cached_tokens is not None]

    tokens_stats = TokenStats(
        reported_usage_count=reported_cnt,
        estimated_usage_count=estimated_cnt,
        missing_usage_count=missing_cnt,
        total_prompt_tokens=sum(prompt_vals) if prompt_vals else None,
        total_completion_tokens=sum(comp_vals) if comp_vals else None,
        total_cached_tokens=sum(cached_vals) if cached_vals else None,
        mean_prompt_tokens=round(sum(prompt_vals) / len(prompt_vals), 2) if prompt_vals else None,
        mean_completion_tokens=round(sum(comp_vals) / len(comp_vals), 2) if comp_vals else None,
    )

    # Quality & per-category breakdown
    evaluated = [r for r in successes if r.correct is not None]
    correct_cnt = sum(1 for r in evaluated if r.correct)
    json_applicable = [r for r in successes if r.json_valid is not None]
    json_valid_cnt = sum(1 for r in json_applicable if r.json_valid)

    by_category: dict[str, dict[str, Any]] = {}
    for r in successes:
        cat_bucket = by_category.setdefault(
            r.category,
            {"evaluated": 0, "correct": 0, "json_applicable": 0, "json_valid": 0},
        )
        if r.correct is not None:
            cat_bucket["evaluated"] += 1
            if r.correct:
                cat_bucket["correct"] += 1
        if r.json_valid is not None:
            cat_bucket["json_applicable"] += 1
            if r.json_valid:
                cat_bucket["json_valid"] += 1

    for bucket in by_category.values():
        ev = bucket["evaluated"]
        ja = bucket["json_applicable"]
        bucket["correctness_rate"] = round(bucket["correct"] / ev, 4) if ev > 0 else None
        bucket["json_validity_rate"] = round(bucket["json_valid"] / ja, 4) if ja > 0 else None

    quality_stats = QualityStats(
        evaluated_count=len(evaluated),
        correct_count=correct_cnt,
        correctness_rate=round(correct_cnt / len(evaluated), 4) if evaluated else None,
        json_applicable_count=len(json_applicable),
        json_valid_count=json_valid_cnt,
        json_validity_rate=(
            round(json_valid_cnt / len(json_applicable), 4) if json_applicable else None
        ),
        by_category=dict(sorted(by_category.items())),
    )

    # Cost: never fabricate zero for unpriced models
    cost_decimals = [
        Decimal(r.estimated_cost_usd) for r in successes if r.estimated_cost_usd is not None
    ]
    priced_cnt = len(cost_decimals)
    unpriced_cnt = len(successes) - priced_cnt
    if priced_cnt > 0:
        total_cost = sum(cost_decimals, Decimal("0")).quantize(_USD_QUANT, rounding=ROUND_HALF_UP)
        mean_cost = (total_cost / Decimal(priced_cnt)).quantize(_USD_QUANT, rounding=ROUND_HALF_UP)
        total_cost_str = decimal_to_str(total_cost)
        mean_cost_str = decimal_to_str(mean_cost)
    else:
        total_cost_str = None
        mean_cost_str = None

    currency = target.pricing.currency if target.pricing is not None else "USD"
    cost_stats = CostStats(
        priced_request_count=priced_cnt,
        unpriced_request_count=unpriced_cnt,
        total_estimated_cost_usd=total_cost_str,
        mean_cost_per_request_usd=mean_cost_str,
        currency=currency,
    )

    caps = target.capabilities
    caps_dict = {
        "supports_streaming": caps.supports_streaming,
        "supports_json_object": caps.supports_json_object,
        "supports_json_schema": caps.supports_json_schema,
        "supports_tool_calling": caps.supports_tool_calling,
        "supports_tools_with_json_schema": caps.supports_tools_with_json_schema,
        "supports_usage_in_stream": caps.supports_usage_in_stream,
        "supports_reasoning_effort": caps.supports_reasoning_effort,
        "supports_system_role": caps.supports_system_role,
        "max_context_tokens": caps.max_context_tokens,
        "max_output_tokens": caps.max_output_tokens,
        "privacy_tier": caps.privacy_tier,
    }

    return ProviderSummary(
        provider_id=target.provider_id,
        model=target.model,
        display_name=target.display_name or f"{target.provider_id}:{target.model}",
        privacy_tier=caps.privacy_tier,
        total_requests=total,
        successful_requests=len(successes),
        failed_requests=len(failures),
        skipped_requests=len(skipped),
        success_rate=round(len(successes) / attempted, 4) if attempted > 0 else None,
        timeout_count=timeout_count,
        timeout_rate=round(timeout_count / attempted, 4) if attempted > 0 else None,
        rate_limit_count=rate_limit_count,
        rate_limit_rate=round(rate_limit_count / attempted, 4) if attempted > 0 else None,
        error_counts=dict(sorted(error_counts.items())),
        latency=summarize_latencies(latency_vals),
        ttft=summarize_latencies(ttft_vals),
        tokens_per_second_mean=(
            round(sum(tps_vals) / len(tps_vals), 2) if tps_vals else None
        ),
        tokens_per_second_median=compute_percentile(tps_vals, 50.0),
        tokens=tokens_stats,
        quality=quality_stats,
        cost=cost_stats,
        declared_capabilities=caps_dict,
        missing_capabilities=_missing_capabilities(caps_dict),
        notes=target.notes,
        result_kind=result_kind,
        is_mock=is_mock,
    )


def _rank_dimension(
    entries: list[tuple[str, float]],
    *,
    higher_is_better: bool,
) -> list[str]:
    ordered = sorted(entries, key=lambda pair: (-pair[1] if higher_is_better else pair[1], pair[0]))
    return [label for label, _val in ordered]


def build_tradeoff_recommendations(
    summaries: list[ProviderSummary],
    *,
    mode: str = "offline",
    min_samples_for_decision: int = 10,
) -> dict[str, Any]:
    """Produces a multi-dimensional trade-off summary without modifying routing config.

    Explicitly marks evidence as insufficient when running offline mocks, comparing
    fewer than two providers, or lacking sufficient completed samples.
    """
    notes: list[str] = []
    contains_mock = any(s.is_mock for s in summaries)
    mock_only = bool(summaries) and all(s.is_mock for s in summaries)
    if mode == "offline" or contains_mock:
        notes.append(
            "MOCK FIXTURE RESULTS — measurements validate pipeline mechanics (streaming, parsing, "
            "errors, timeouts, cost math), NOT real LLM quality, latency, throughput, or pricing."
        )
    if mode == "local":
        notes.append(
            "Local in-process inference run: zero external API spend, zero cloud fallback."
        )
    if len(summaries) < 2:
        notes.append("Fewer than two providers evaluated; comparative ranking is unavailable.")

    low_sample = [
        s.display_name
        for s in summaries
        if (s.successful_requests + s.failed_requests) < min_samples_for_decision
    ]
    if low_sample:
        notes.append(
            f"Sample size below {min_samples_for_decision} for: {', '.join(low_sample)}."
        )

    evidence_sufficient = bool(
        mode == "live" and not contains_mock and len(summaries) >= 2 and not low_sample
    )
    ranking_basis = (
        "mock_fixture_pipeline_check"
        if mock_only
        else ("mixed_mock_and_real" if contains_mock else ("local_model" if mode == "local" else "live_provider"))
    )

    reliability_vals = [
        (s.display_name, s.success_rate) for s in summaries if s.success_rate is not None
    ]
    latency_vals = [
        (s.display_name, s.latency.median_ms)
        for s in summaries
        if s.latency.median_ms is not None
    ]
    ttft_vals = [
        (s.display_name, s.ttft.median_ms)
        for s in summaries
        if s.ttft.median_ms is not None
    ]
    quality_vals = [
        (s.display_name, s.quality.correctness_rate)
        for s in summaries
        if s.quality.correctness_rate is not None
    ]
    cost_vals = [
        (s.display_name, float(s.cost.mean_cost_per_request_usd))
        for s in summaries
        if s.cost.mean_cost_per_request_usd is not None
    ]
    unpriced = [
        s.display_name for s in summaries if s.cost.mean_cost_per_request_usd is None
    ]
    if unpriced:
        notes.append(
            f"Verified pricing missing for: {', '.join(unpriced)} (excluded from cost ranking)."
        )

    capability_matrix = {
        s.display_name: {
            "declared_supported_count": sum(
                1
                for k, v in s.declared_capabilities.items()
                if k.startswith("supports_") and v is True
            ),
            "missing": list(s.missing_capabilities),
            "privacy_tier": s.privacy_tier,
        }
        for s in summaries
    }

    return {
        "evidence_sufficient": evidence_sufficient,
        "contains_mock_results": contains_mock,
        "mock_only": mock_only,
        "real_model_comparison_allowed": evidence_sufficient,
        "ranking_basis": ranking_basis,
        "overall_winner": None,  # Deliberately never collapses trade-offs into one winner
        "production_routing_modified": False,
        "dimensions": {
            "reliability_order": _rank_dimension(reliability_vals, higher_is_better=True),
            "median_latency_order": _rank_dimension(latency_vals, higher_is_better=False),
            "median_ttft_order": _rank_dimension(ttft_vals, higher_is_better=False),
            "correctness_order": _rank_dimension(quality_vals, higher_is_better=True),
            "mean_cost_order": _rank_dimension(cost_vals, higher_is_better=False),
            "capabilities": capability_matrix,
        },
        "tradeoff_notes": notes,
    }
