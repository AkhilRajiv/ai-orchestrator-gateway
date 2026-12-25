"""Asynchronous multi-provider benchmark runner (Phase 3.5).

Reuses ``LLMProvider``, ``ProviderRegistry``, ``PricingTable``, ``UsageMetrics``,
``is_pii_allowed_for_provider``, and ``redact_secrets`` from ``app.providers``.

Safety invariants:
- Offline mode is default and never makes network calls.
- Live mode raises ``PermissionError`` unless ``live_confirmed=True`` is explicitly passed.
- Never stores raw prompts containing PII or plaintext secrets in results.
"""

from __future__ import annotations

import asyncio
import platform
import subprocess
import sys
import time
from datetime import datetime, timezone
from typing import Any

from app.benchmark.evaluator import evaluate_response
from app.benchmark.models import (
    BenchmarkCase,
    BenchmarkReport,
    BenchmarkRunConfig,
    CaseResult,
    ProviderTargetConfig,
    decimal_to_str,
)
from app.benchmark.stats import aggregate_provider_results, build_tradeoff_recommendations
from app.providers.base import (
    InferenceRequest,
    LLMProvider,
    ProviderError,
    ProviderErrorCode,
    ResponseFormatSpec,
    UsageMetrics,
    is_pii_allowed_for_provider,
    redact_secrets,
)
from app.providers.pricing import PricingTable, estimate_cost_usd
from app.providers.registry import ProviderRegistry


def _detect_git_sha() -> str | None:
    try:
        proc = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            timeout=3,
            check=False,
        )
        if proc.returncode == 0:
            sha = proc.stdout.strip()
            return sha or None
    except Exception:
        pass
    return None


def _build_inference_request(
    case: BenchmarkCase,
    target: ProviderTargetConfig,
    config: BenchmarkRunConfig,
    *,
    stream: bool,
) -> InferenceRequest:
    fmt_type = case.response_format_type
    json_schema = case.json_schema if fmt_type == "json_schema" else None
    if fmt_type == "json_schema" and not target.capabilities.supports_json_schema:
        # Downgrade to json_object only when target explicitly supports it; otherwise text
        fmt_type = "json_object" if target.capabilities.supports_json_object else "text"
        json_schema = None
    elif fmt_type == "json_object" and not target.capabilities.supports_json_object:
        fmt_type = "text"

    return InferenceRequest(
        messages=case.messages,
        model=target.model,
        temperature=case.temperature,
        max_tokens=min(case.max_tokens, target.capabilities.max_output_tokens),
        stream=stream,
        response_format=ResponseFormatSpec(type=fmt_type, json_schema=json_schema),
        timeout_seconds=config.timeout_seconds,
        request_id=f"bench-{target.provider_id}-{case.case_id}",
        trace_id=f"bench-{case.case_id}",
    )


def _extract_usage_fields(
    usage: UsageMetrics | None,
    target: ProviderTargetConfig,
    pricing_table: PricingTable | None,
) -> tuple[int | None, int | None, int | None, int | None, str, str | None]:
    if usage is None:
        return None, None, None, None, "missing", None

    source = "estimated" if usage.estimated else "reported"
    cost_dec = usage.estimated_cost_usd
    if cost_dec is None:
        if target.pricing is not None:
            cost_dec = estimate_cost_usd(usage, target.pricing)
        elif pricing_table is not None:
            cost_dec = pricing_table.estimate_cost(target.provider_id, target.model, usage)

    return (
        usage.prompt_tokens,
        usage.completion_tokens,
        usage.cached_tokens,
        usage.total_tokens,
        source,
        decimal_to_str(cost_dec),
    )


def _compute_tokens_per_second(
    completion_tokens: int | None,
    total_latency_ms: float,
    ttft_ms: float | None,
) -> float | None:
    if completion_tokens is None or completion_tokens <= 0:
        return None
    gen_ms = (
        (total_latency_ms - ttft_ms)
        if (ttft_ms is not None and total_latency_ms > ttft_ms)
        else total_latency_ms
    )
    if gen_ms <= 0.0:
        return None
    return round(completion_tokens / (gen_ms / 1000.0), 2)


async def _run_single_case(
    provider: LLMProvider,
    target: ProviderTargetConfig,
    case: BenchmarkCase,
    config: BenchmarkRunConfig,
    pricing_table: PricingTable | None,
    zdr_approved: frozenset[str],
) -> CaseResult:
    # Enforce privacy gate even in benchmark mode.
    if case.contains_pii:
        allowed_by_tier = is_pii_allowed_for_provider(
            target.capabilities,
            zdr_approved_by_policy=(target.provider_id.lower() in zdr_approved),
        )
        if not config.allow_pii_prompts or not allowed_by_tier:
            return CaseResult(
                provider_id=target.provider_id,
                model=target.model,
                case_id=case.case_id,
                category=case.category,
                difficulty=case.difficulty,
                status="skipped",
                skipped_reason="pii_blocked_by_policy",
            )

    use_stream = bool(config.stream and target.capabilities.supports_streaming)
    req = _build_inference_request(case, target, config, stream=use_stream)
    start = time.perf_counter()

    try:
        if use_stream:
            text_parts: list[str] = []
            ttft_ms: float | None = None
            usage: UsageMetrics | None = None
            finish_reason: str | None = None
            stream_iter = provider.stream(req)
            try:
                async for chunk in stream_iter:
                    if chunk.error is not None:
                        raise chunk.error
                    if chunk.delta_text:
                        if ttft_ms is None:
                            ttft_ms = round((time.perf_counter() - start) * 1000.0, 2)
                        text_parts.append(chunk.delta_text)
                    if chunk.usage is not None:
                        usage = chunk.usage
                    if chunk.finish_reason is not None:
                        finish_reason = chunk.finish_reason
            finally:
                aclose = getattr(stream_iter, "aclose", None)
                if aclose is not None:
                    try:
                        await aclose()
                    except Exception:
                        pass
            total_ms = round((time.perf_counter() - start) * 1000.0, 2)
            content = "".join(text_parts)
        else:
            resp = await asyncio.wait_for(
                provider.generate(req), timeout=config.timeout_seconds
            )
            total_ms = round((time.perf_counter() - start) * 1000.0, 2)
            ttft_ms = None
            content = resp.content
            usage = resp.usage
            finish_reason = resp.finish_reason
    except asyncio.TimeoutError:
        total_ms = round((time.perf_counter() - start) * 1000.0, 2)
        return CaseResult(
            provider_id=target.provider_id,
            model=target.model,
            case_id=case.case_id,
            category=case.category,
            difficulty=case.difficulty,
            status="error",
            error_code=ProviderErrorCode.TIMEOUT.value,
            error_detail="Request exceeded configured benchmark timeout.",
            streamed=use_stream,
            total_latency_ms=total_ms,
        )
    except ProviderError as err:
        total_ms = round((time.perf_counter() - start) * 1000.0, 2)
        return CaseResult(
            provider_id=target.provider_id,
            model=target.model,
            case_id=case.case_id,
            category=case.category,
            difficulty=case.difficulty,
            status="error",
            error_code=err.code.value,
            error_detail=redact_secrets(err.message)[:200],
            streamed=use_stream,
            total_latency_ms=total_ms,
        )
    except Exception as exc:
        total_ms = round((time.perf_counter() - start) * 1000.0, 2)
        return CaseResult(
            provider_id=target.provider_id,
            model=target.model,
            case_id=case.case_id,
            category=case.category,
            difficulty=case.difficulty,
            status="error",
            error_code=ProviderErrorCode.PROVIDER_UNAVAILABLE.value,
            error_detail=redact_secrets(f"{type(exc).__name__}")[:120],
            streamed=use_stream,
            total_latency_ms=total_ms,
        )

    prompt_t, comp_t, cached_t, total_t, usage_src, cost_str = _extract_usage_fields(
        usage, target, pricing_table
    )
    tps = _compute_tokens_per_second(comp_t, total_ms, ttft_ms)
    is_correct, json_valid, checks = evaluate_response(case, content)

    return CaseResult(
        provider_id=target.provider_id,
        model=target.model,
        case_id=case.case_id,
        category=case.category,
        difficulty=case.difficulty,
        status="success",
        streamed=use_stream,
        ttft_ms=ttft_ms,
        total_latency_ms=total_ms,
        tokens_per_second=tps,
        prompt_tokens=prompt_t,
        completion_tokens=comp_t,
        cached_tokens=cached_t,
        total_tokens=total_t,
        usage_source=usage_src,
        estimated_cost_usd=cost_str,
        json_valid=json_valid,
        correct=is_correct,
        checks=tuple(checks),
        finish_reason=finish_reason,
        output_char_len=len(content),
    )


async def run_benchmark(
    registry: ProviderRegistry,
    targets: list[ProviderTargetConfig],
    cases: list[BenchmarkCase],
    config: BenchmarkRunConfig,
    *,
    pricing_table: PricingTable | None = None,
    dataset_metadata: dict[str, Any] | None = None,
    live_confirmed: bool = False,
) -> BenchmarkReport:
    """Executes benchmark cases across configured targets and returns a ``BenchmarkReport``."""
    if config.mode == "live" and not live_confirmed:
        raise PermissionError(
            "Live benchmarking is disabled by default. Pass live_confirmed=True (--confirm-live) "
            "to explicitly authorize live provider requests."
        )

    bounded_cases = cases[: config.max_requests_per_provider]
    zdr_approved = frozenset(p.strip().lower() for p in config.zdr_approved_providers if p.strip())
    all_results: list[CaseResult] = []
    summaries = []

    for target in targets:
        provider = registry.get(target.provider_id)
        if provider is None:
            provider_results = [
                CaseResult(
                    provider_id=target.provider_id,
                    model=target.model,
                    case_id=case.case_id,
                    category=case.category,
                    difficulty=case.difficulty,
                    status="skipped",
                    skipped_reason="provider_not_registered",
                )
                for case in bounded_cases
            ]
        else:
            semaphore = asyncio.Semaphore(config.concurrency)

            async def _bounded_call(case: BenchmarkCase) -> CaseResult:
                async with semaphore:
                    if config.delay_between_requests_seconds > 0:
                        await asyncio.sleep(config.delay_between_requests_seconds)
                    return await _run_single_case(
                        provider, target, case, config, pricing_table, zdr_approved
                    )

            # Deterministic ordering of CaseResults matching input cases
            provider_results = list(
                await asyncio.gather(*(_bounded_call(c) for c in bounded_cases))
            )

        all_results.extend(provider_results)
        summaries.append(aggregate_provider_results(target, provider_results))

    recommendations = build_tradeoff_recommendations(summaries, mode=config.mode)
    env_info: dict[str, Any] = {
        "python_version": sys.version.split()[0],
        "platform": platform.platform(),
        "git_sha": _detect_git_sha(),
    }
    config_dict = {
        "mode": config.mode,
        "stream": config.stream,
        "concurrency": config.concurrency,
        "max_requests_per_provider": config.max_requests_per_provider,
        "timeout_seconds": config.timeout_seconds,
        "max_retries": config.max_retries,
        "delay_between_requests_seconds": config.delay_between_requests_seconds,
        "allow_pii_prompts": config.allow_pii_prompts,
        "zdr_approved_providers": list(config.zdr_approved_providers),
        "dataset_version": config.dataset_version,
        "target_count": len(targets),
        "case_count": len(bounded_cases),
    }

    return BenchmarkReport(
        schema_version="1.0",
        generated_at=datetime.now(timezone.utc).isoformat(),
        mode=config.mode,
        environment=env_info,
        config=config_dict,
        dataset_summary=dict(dataset_metadata or {"selected_count": len(bounded_cases)}),
        summaries=tuple(summaries),
        recommendations=recommendations,
        results=tuple(all_results),
    )
