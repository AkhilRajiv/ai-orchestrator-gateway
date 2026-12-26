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
import os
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
from app.providers.openai_compat import OpenAICompatibleAdapter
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


def _read_device_mem_info_mb(torch_mod: Any) -> tuple[float | None, float | None]:
    mem_get_info = getattr(torch_mod.cuda, "mem_get_info", None)
    if mem_get_info is None:
        return None, None
    try:
        free_b, total_b = mem_get_info(0)
        return round(free_b / (1024 * 1024), 1), round(total_b / (1024 * 1024), 1)
    except Exception:
        return None, None


def _collect_local_runtime_info(
    registry: ProviderRegistry,
    targets: list[ProviderTargetConfig],
    *,
    stage_cuda_before: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Captures hardware/memory/inference config without importing torch if absent."""
    info: dict[str, Any] = {
        "cpu_count": os.cpu_count(),
        "local_files_only": os.environ.get("HF_HUB_OFFLINE") == "1",
        "models": [],
    }
    for target in targets:
        provider = registry.get(target.provider_id)
        engine = getattr(provider, "engine", None)
        if engine is not None:
            info["models"].append({
                "provider_id": target.provider_id,
                "model_id": getattr(engine, "model_id", target.model),
                "device": getattr(engine, "device", "unknown"),
                "dtype": getattr(engine, "dtype", None),
                "max_context_tokens": getattr(engine, "max_context_tokens", None),
                "local_files_only": getattr(engine, "local_files_only", None),
                "output_scores_enabled": getattr(engine, "last_output_scores_enabled", None),
            })
    torch_mod = sys.modules.get("torch")
    if torch_mod is not None:
        info["torch_version"] = getattr(torch_mod, "__version__", None)
        try:
            if torch_mod.cuda.is_available():
                props = torch_mod.cuda.get_device_properties(0)
                total_vram_mb = round(props.total_memory / (1024 * 1024), 1)
                dev_free_after, dev_total_mb = _read_device_mem_info_mb(torch_mod)
                max_reserved_fn = getattr(torch_mod.cuda, "max_memory_reserved", None)
                peak_reserved_mb = (
                    round(max_reserved_fn(0) / (1024 * 1024), 1)
                    if max_reserved_fn is not None
                    else None
                )
                cuda_info: dict[str, Any] = {
                    "device_name": torch_mod.cuda.get_device_name(0),
                    "total_vram_mb": total_vram_mb,
                    "device_total_vram_mb": dev_total_mb if dev_total_mb is not None else total_vram_mb,
                    "device_free_after_mb": dev_free_after,
                    "allocated_after_mb": round(torch_mod.cuda.memory_allocated(0) / (1024 * 1024), 1),
                    "reserved_after_mb": round(torch_mod.cuda.memory_reserved(0) / (1024 * 1024), 1),
                    "peak_allocated_mb": round(torch_mod.cuda.max_memory_allocated(0) / (1024 * 1024), 1),
                    "peak_reserved_mb": peak_reserved_mb,
                }
                if stage_cuda_before is not None:
                    cuda_info.update(stage_cuda_before)
                info["cuda"] = cuda_info
        except Exception:
            pass
    return info


def _snapshot_cuda_before() -> dict[str, Any] | None:
    torch_mod = sys.modules.get("torch")
    if torch_mod is None:
        return None
    try:
        if not torch_mod.cuda.is_available():
            return None
        torch_mod.cuda.reset_peak_memory_stats(0)
        dev_free_before, _dev_total = _read_device_mem_info_mb(torch_mod)
        return {
            "allocated_before_mb": round(torch_mod.cuda.memory_allocated(0) / (1024 * 1024), 1),
            "reserved_before_mb": round(torch_mod.cuda.memory_reserved(0) / (1024 * 1024), 1),
            "device_free_before_mb": dev_free_before,
        }
    except Exception:
        return None


async def run_benchmark(
    registry: ProviderRegistry,
    targets: list[ProviderTargetConfig],
    cases: list[BenchmarkCase],
    config: BenchmarkRunConfig,
    *,
    pricing_table: PricingTable | None = None,
    dataset_metadata: dict[str, Any] | None = None,
    live_confirmed: bool = False,
    initial_warnings: list[str] | tuple[str, ...] = (),
) -> BenchmarkReport:
    """Executes benchmark cases across configured targets and returns a ``BenchmarkReport``.

    Safety guarantees:
    - Offline mode permits mock targets only (never invokes ``OpenAICompatibleAdapter``).
    - Local mode permits ``local_inprocess`` targets only (never falls back to cloud).
    - Live mode requires ``live_confirmed=True``, enforces ``max_retries == 0``, and skips
      any cloud target whose ``live_benchmark_enabled`` is False (or unverified under
      ``zero_cost_policy=True``) with an explicit warning.
    """
    if config.mode == "live":
        if not live_confirmed:
            raise PermissionError(
                "Live benchmarking is disabled by default. Pass live_confirmed=True (--confirm-live) "
                "to explicitly authorize live provider requests."
            )
        if config.max_retries != 0:
            raise ValueError(
                "max_retries must be 0 in live benchmark mode (zero-cost safeguard)."
            )

    bounded_cases = cases[: config.max_requests_per_provider]
    zdr_approved = frozenset(p.strip().lower() for p in config.zdr_approved_providers if p.strip())
    all_results: list[CaseResult] = []
    summaries = []
    warnings: list[str] = [redact_secrets(str(w)) for w in initial_warnings if str(w).strip()]
    cuda_before = _snapshot_cuda_before() if config.mode == "local" else None

    for target in targets:
        provider = registry.get(target.provider_id)

        if config.mode == "offline":
            if target.adapter_type != "mock" or isinstance(provider, OpenAICompatibleAdapter):
                raise PermissionError(
                    f"Offline benchmark mode blocks non-mock target '{target.provider_id}' "
                    f"(adapter_type={target.adapter_type!r}); zero external calls permitted."
                )
        elif config.mode == "local":
            if target.adapter_type != "local_inprocess" or isinstance(provider, OpenAICompatibleAdapter):
                raise PermissionError(
                    f"Local benchmark mode blocks non-local target '{target.provider_id}' "
                    f"(adapter_type={target.adapter_type!r}); cloud fallback is prohibited."
                )

        skip_reason: str | None = None
        if config.mode == "live" and not target.live_benchmark_enabled:
            warnings.append(
                f"BLOCKED: Provider '{target.provider_id}' ({target.model}) is disabled for live "
                "benchmarking (live_benchmark_enabled=False; zero-cost policy)."
            )
            skip_reason = "live_benchmark_disabled_zero_cost"
        elif config.mode == "live" and config.zero_cost_policy and not target.zero_cost_verified:
            warnings.append(
                f"BLOCKED: Provider '{target.provider_id}' ({target.model}) is not verified as "
                "zero-cost (zero_cost_verified=False; zero-cost policy)."
            )
            skip_reason = "zero_cost_not_verified"
        elif provider is None:
            if config.mode == "local":
                warnings.append(
                    f"WARNING: Local provider '{target.provider_id}' is unavailable; "
                    "skipping without cloud fallback."
                )
                skip_reason = "local_engine_unavailable"
            else:
                warnings.append(
                    f"WARNING: Provider '{target.provider_id}' ({target.model}) is unavailable "
                    "or not registered; skipping without fallback."
                )
                skip_reason = "provider_not_registered"

        if target.adapter_type == "mock":
            result_kind = "mock_fixture"
        elif target.adapter_type == "local_inprocess":
            result_kind = "local_model"
        else:
            result_kind = "live_provider"

        if skip_reason is not None or provider is None:
            provider_results = [
                CaseResult(
                    provider_id=target.provider_id,
                    model=target.model,
                    case_id=case.case_id,
                    category=case.category,
                    difficulty=case.difficulty,
                    status="skipped",
                    skipped_reason=skip_reason or "provider_not_registered",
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
        summaries.append(
            aggregate_provider_results(target, provider_results, result_kind=result_kind)
        )

    recommendations = build_tradeoff_recommendations(summaries, mode=config.mode)
    contains_mock_results = any(s.is_mock for s in summaries)
    mock_only = bool(summaries) and all(s.is_mock for s in summaries)
    env_info: dict[str, Any] = {
        "python_version": sys.version.split()[0],
        "platform": platform.platform(),
        "git_sha": _detect_git_sha(),
    }
    if config.mode == "local":
        env_info["local_runtime"] = _collect_local_runtime_info(
            registry, targets, stage_cuda_before=cuda_before
        )
    config_dict = {
        "mode": config.mode,
        "stream": config.stream,
        "concurrency": config.concurrency,
        "max_requests_per_provider": config.max_requests_per_provider,
        "timeout_seconds": config.timeout_seconds,
        "max_retries": config.max_retries,
        "delay_between_requests_seconds": config.delay_between_requests_seconds,
        "allow_pii_prompts": config.allow_pii_prompts,
        "allow_external_fallback": config.allow_external_fallback,
        "zero_cost_policy": config.zero_cost_policy,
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
        contains_mock_results=contains_mock_results,
        mock_only=mock_only,
        warnings=tuple(warnings),
    )
