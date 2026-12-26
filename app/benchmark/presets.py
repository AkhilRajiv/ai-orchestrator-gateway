"""Declarative provider presets, JSON target loader, and offline MockProvider fixtures (Phase 3.5).

Zero hardcoded vendor routing logic, zero assumed ZDR compliance, zero invented pricing.
"""

from __future__ import annotations

import asyncio
import json
import os
from decimal import Decimal
from pathlib import Path
from typing import Any

from app.benchmark.models import BenchmarkCase, ProviderTargetConfig
from app.providers.base import (
    InferenceRequest,
    ProviderCapabilities,
    ProviderError,
    ProviderErrorCode,
    UsageMetrics,
)
from app.providers.mock import MockProvider
from app.providers.pricing import ModelPricing, PricingTable
from app.providers.registry import ProviderRegistry
from app.providers.security import validate_secret_env_ref


def build_default_provider_presets() -> dict[str, ProviderTargetConfig]:
    """Declarative OpenAI-compatible target templates for Groq, Gemini, and OpenRouter.

    Notes:
    - All cloud presets are DISABLED for live benchmarking by default
      (``live_benchmark_enabled=False``, ``zero_cost_verified=False``) under the zero-cost policy.
    - Model IDs remain configurable via environment or JSON targets (no speculative defaults).
    - Privacy tier defaults conservatively to ``standard_no_train``; ZDR is NEVER assumed.
    - Verified pricing is left ``None`` until supplied explicitly by the operator.
    """
    return {
        "groq": ProviderTargetConfig(
            provider_id="groq",
            model=os.environ.get("GROQ_MODEL", "llama-3.1-8b-instant").strip(),
            adapter_type="openai_compat",
            base_url=os.environ.get("GROQ_BASE_URL", "https://api.groq.com/openai/v1").strip(),
            secret_env_ref="GROQ_API_KEY",
            capabilities=ProviderCapabilities(
                supports_streaming=True,
                supports_json_object=True,
                supports_json_schema=False,
                supports_tool_calling=True,
                supports_tools_with_json_schema=False,
                supports_usage_in_stream=True,
                supports_reasoning_effort=False,
                supports_system_role=True,
                max_context_tokens=8192,
                max_output_tokens=4096,
                privacy_tier="standard_no_train",
            ),
            pricing=None,
            display_name="Groq (OpenAI-compat)",
            notes=(
                "Disabled under zero-cost policy. Keep existing credential untouched; confirm "
                "credential safety, active model ID, and account-specific limits in Groq Console "
                "before any future live use."
            ),
            live_benchmark_enabled=False,
            zero_cost_verified=False,
            free_tier_notes=(
                "Free tier requires no card for prototyping with org-level RPM/RPD/TPM/TPD caps "
                "(console.groq.com/settings/limits is authoritative). Legacy models rotate/deprecate "
                "frequently; do not assume llama-3.1-8b-instant is active or free without checking Console."
            ),
            allow_cloud_fallback=False,
        ),
        "gemini": ProviderTargetConfig(
            provider_id="gemini",
            model=os.environ.get("GEMINI_MODEL", "SET_ACTIVE_GEMINI_MODEL").strip(),
            adapter_type="openai_compat",
            base_url=os.environ.get(
                "GEMINI_BASE_URL",
                "https://generativelanguage.googleapis.com/v1beta/openai",
            ).strip(),
            secret_env_ref="GEMINI_API_KEY",
            capabilities=ProviderCapabilities(
                supports_streaming=True,
                supports_json_object=True,
                supports_json_schema=True,
                supports_tool_calling=True,
                supports_tools_with_json_schema=False,
                supports_usage_in_stream=False,
                supports_reasoning_effort=False,
                supports_system_role=True,
                max_context_tokens=32768,
                max_output_tokens=4096,
                privacy_tier="standard_no_train",
            ),
            pricing=None,
            display_name="Google Gemini (OpenAI-compat)",
            notes=(
                "Disabled under zero-cost policy. Do not assume free-tier eligibility or hardcode "
                "future model IDs; linking Cloud billing converts the entire project to Paid Tier."
            ),
            live_benchmark_enabled=False,
            zero_cost_verified=False,
            free_tier_notes=(
                "Free tier exists on select models with RPM/TPM/RPD caps, but unpaid prompts/outputs "
                "are used to improve Google products (human review possible, non-deletable). Linking "
                "a billing account removes the free allowance for the entire project."
            ),
            allow_cloud_fallback=False,
        ),
        "openrouter": ProviderTargetConfig(
            provider_id="openrouter",
            model=os.environ.get("OPENROUTER_MODEL", "SET_ACTIVE_OPENROUTER_MODEL").strip(),
            adapter_type="openai_compat",
            base_url=os.environ.get("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1").strip(),
            secret_env_ref="OPENROUTER_API_KEY",
            capabilities=ProviderCapabilities(
                supports_streaming=True,
                supports_json_object=True,
                supports_json_schema=False,
                supports_tool_calling=True,
                supports_tools_with_json_schema=False,
                supports_usage_in_stream=True,
                supports_reasoning_effort=False,
                supports_system_role=True,
                max_context_tokens=16384,
                max_output_tokens=4096,
                privacy_tier="standard_no_train",
            ),
            pricing=None,
            display_name="OpenRouter (OpenAI-compat)",
            notes=(
                "Disabled under zero-cost policy. Free models may have broader data-retention "
                "policies and daily caps; never send sensitive or PII prompts."
            ),
            live_benchmark_enabled=False,
            zero_cost_verified=False,
            free_tier_notes=(
                ":free models and openrouter/free are $0/M tokens, but unfunded accounts (<$10 lifetime "
                "credits) are capped at 20 RPM and 50 RPD (failed calls count toward RPD; 60-case suite "
                "exceeds 50 RPD). Paid add-ons require positive balance; host policies may retain/train."
            ),
            allow_cloud_fallback=False,
        ),
    }


def build_local_qwen_target(model_id: str | None = None) -> ProviderTargetConfig:
    """Declarative target for the optional in-process local Qwen engine (zero cloud spend)."""
    resolved_model = (model_id or "Qwen/Qwen2.5-1.5B-Instruct").strip()
    return ProviderTargetConfig(
        provider_id="local_qwen",
        model=resolved_model,
        adapter_type="local_inprocess",
        base_url=None,
        secret_env_ref=None,
        capabilities=ProviderCapabilities(
            supports_streaming=False,
            supports_json_object=True,
            supports_json_schema=False,
            supports_tool_calling=False,
            supports_tools_with_json_schema=False,
            supports_usage_in_stream=False,
            supports_reasoning_effort=False,
            supports_system_role=True,
            max_context_tokens=4096,
            max_output_tokens=1024,
            privacy_tier="local_private",
        ),
        pricing=None,
        display_name="Local Qwen (in-process GPU/CPU)",
        notes=(
            "Optional local inference only (zero API cost, zero cloud fallback). Uses raw-text "
            "prompting for text cases, RFC 8259 JSON directive for generic JSON cases, and preserves "
            "the legacy gateway envelope when explicitly requested."
        ),
        live_benchmark_enabled=False,
        zero_cost_verified=True,
        free_tier_notes="Runs locally with zero external API charges.",
        allow_cloud_fallback=False,
    )


def build_local_qwen_registry(
    local_engine: Any,
    *,
    model_id: str | None = None,
) -> tuple[ProviderRegistry, list[ProviderTargetConfig], PricingTable]:
    """Wraps an already-loaded local engine with zero ML imports and zero cloud providers."""
    from app.providers.local_engine import LocalEngineProvider

    registry = ProviderRegistry()
    pricing_table = PricingTable()
    provider = LocalEngineProvider(
        local_engine,
        provider_id="local_qwen",
        model_id=model_id,
    )
    registry.register(provider)
    target = build_local_qwen_target(model_id=provider.model_id)
    return registry, [target], pricing_table


def try_load_local_qwen_engine(
    *,
    local_inference_enabled: bool,
    local_files_only: bool = True,
) -> Any:
    """Lazily imports and instantiates ``LocalInferenceEngine`` only when explicitly enabled.

    Preserves CPU-first compatibility: never imports torch/transformers unless
    ``local_inference_enabled=True``. Enforces offline-only cache loading when
    ``local_files_only=True``. Never falls back to external cloud providers.
    """
    if not local_inference_enabled:
        raise RuntimeError(
            "Local inference is disabled (LOCAL_INFERENCE_ENABLED=false). "
            "Enable it explicitly to run --mode local; no cloud fallback will occur."
        )
    if local_files_only:
        from app.config import settings

        os.environ.setdefault("HF_HOME", settings.HF_HOME_DEFAULT)
        os.environ.setdefault("TORCH_HOME", settings.TORCH_HOME_DEFAULT)
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"
    try:
        from app.local_ml import LocalInferenceEngine
    except ImportError as exc:
        raise RuntimeError(
            f"Optional local ML dependencies are unavailable ({type(exc).__name__}). "
            "No cloud fallback will occur."
        ) from exc
    import inspect

    params = inspect.signature(LocalInferenceEngine.__init__).parameters
    if "local_files_only" in params or any(
        p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()
    ):
        return LocalInferenceEngine(local_files_only=local_files_only)
    return LocalInferenceEngine()


def load_targets_from_json(path: str | Path) -> list[ProviderTargetConfig]:
    """Loads arbitrary OpenAI-compatible benchmark targets from a JSON config file.

    Validates ``secret_env_ref`` strictly against ``DEFAULT_ALLOWED_SECRET_ENV_REFS``.
    """
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(raw, dict) or "targets" not in raw or not isinstance(raw["targets"], list):
        raise ValueError("Target config JSON must contain a 'targets' list.")

    targets: list[ProviderTargetConfig] = []
    for entry in raw["targets"]:
        if not isinstance(entry, dict):
            raise ValueError("Each target entry must be a JSON object.")
        env_ref = validate_secret_env_ref(entry.get("secret_env_ref"))
        caps_raw = entry.get("capabilities") or {}
        caps = ProviderCapabilities(**caps_raw)
        pricing_raw = entry.get("pricing")
        pricing: ModelPricing | None = None
        if pricing_raw is not None:
            pricing = ModelPricing(
                input_per_million=Decimal(str(pricing_raw["input_per_million"])),
                output_per_million=Decimal(str(pricing_raw["output_per_million"])),
                cached_input_per_million=(
                    Decimal(str(pricing_raw["cached_input_per_million"]))
                    if pricing_raw.get("cached_input_per_million") is not None
                    else None
                ),
                currency=str(pricing_raw.get("currency", "USD")),
            )
        adapter_type = str(entry.get("adapter_type", "openai_compat")).strip()
        if adapter_type not in ("openai_compat", "mock", "local_inprocess"):
            raise ValueError(f"Unsupported adapter_type: {adapter_type!r}")
        provider_id = str(entry["provider_id"]).strip().lower()
        model = str(entry["model"]).strip()
        if not provider_id or not model:
            raise ValueError("Each target entry must specify non-empty 'provider_id' and 'model'.")
        targets.append(
            ProviderTargetConfig(
                provider_id=provider_id,
                model=model,
                adapter_type=adapter_type,
                base_url=entry.get("base_url"),
                secret_env_ref=env_ref,
                capabilities=caps,
                pricing=pricing,
                extra_headers=dict(entry.get("extra_headers") or {}),
                display_name=str(entry.get("display_name", "")),
                notes=str(entry.get("notes", "")),
                live_benchmark_enabled=bool(entry.get("live_benchmark_enabled", False)),
                zero_cost_verified=bool(entry.get("zero_cost_verified", False)),
                free_tier_notes=str(entry.get("free_tier_notes", "")),
                allow_cloud_fallback=bool(entry.get("allow_cloud_fallback", False)),
            )
        )
    return targets


def _deterministic_fixture_answer(case: BenchmarkCase) -> str:
    """Produces a clean, deterministic fixture answer for offline pipeline verification."""
    if case.criteria.json_spec is not None or case.response_format_type in ("json_object", "json_schema"):
        obj: dict[str, Any] = {}
        spec = case.criteria.json_spec
        if spec is not None:
            for key in spec.required_keys:
                if key in spec.exact_values:
                    obj[key] = spec.exact_values[key]
                elif key in spec.enum_values and spec.enum_values[key]:
                    obj[key] = spec.enum_values[key][0]
                else:
                    tname = spec.field_types.get(key, "str")
                    obj[key] = {
                        "str": "ok",
                        "int": 1,
                        "float": 1.5,
                        "bool": True,
                        "list": ["item"],
                        "dict": {"key": "value"},
                    }.get(tname, "ok")
        else:
            obj["status"] = "ok"
        return json.dumps(obj)

    if case.criteria.must_be_valid_python:
        parts = list(case.criteria.must_contain_all)
        func_hint = next((p for p in parts if p.startswith("def ")), None)
        body = "def solution(x):\n    return x\n"
        if func_hint:
            sig = func_hint if "(" in func_hint else f"{func_hint}(x):"
            if not sig.endswith(":"):
                sig += ":"
            body = f"{sig}\n    return None\n"
        extra = " ".join(p for p in parts if p != func_hint)
        if extra:
            body += f"# {extra}\n"
        return body

    tokens: list[str] = []
    if case.criteria.must_contain_all:
        tokens.extend(case.criteria.must_contain_all)
    elif case.criteria.must_contain_any:
        tokens.append(case.criteria.must_contain_any[0])
    else:
        tokens.append("ok")

    text = " ".join(tokens)
    if case.criteria.exact_line_count is not None:
        needed = case.criteria.exact_line_count
        lines = [text] + [f"line {i}" for i in range(2, needed + 1)]
        text = "\n".join(lines)
    if case.criteria.min_words is not None:
        while len(text.split()) < case.criteria.min_words:
            text += " detail"
    return text


def build_offline_mock_registry(
    cases: list[BenchmarkCase],
) -> tuple[ProviderRegistry, list[ProviderTargetConfig], PricingTable]:
    """Builds a reproducible 3-provider offline MockProvider suite (zero network calls).

    Exercises:
    - ``mock_fast_priced``: streaming TTFT, reported usage, explicit test pricing.
    - ``mock_nonstream_unpriced``: non-streaming fallback, missing pricing (cost must stay None),
      missing usage on selected cases.
    - ``mock_flaky_partial``: invalid JSON, TIMEOUT, RATE_LIMITED, and partial failures.
    """
    registry = ProviderRegistry()
    pricing_table = PricingTable()

    # Synthetic unit-test rate solely to exercise Decimal cost calculation (NOT a real vendor price).
    mock_rate = ModelPricing(
        input_per_million=Decimal("0.50"),
        output_per_million=Decimal("1.50"),
        currency="USD",
    )
    pricing_table.register("mock_fast_priced", "mock-fast-v1", mock_rate)

    fast_map = {c.case_id: _deterministic_fixture_answer(c) for c in cases}

    def _fast_resp(req: InferenceRequest) -> str:
        cid = req.trace_id.replace("bench-", "", 1)
        return fast_map.get(cid, "ok")

    fast_provider = MockProvider(
        provider_id="mock_fast_priced",
        default_response=_fast_resp,
        models={
            "mock-fast-v1": ProviderCapabilities(
                supports_streaming=True,
                supports_json_object=True,
                supports_json_schema=True,
                supports_tool_calling=True,
                supports_usage_in_stream=True,
                privacy_tier="local_private",
            )
        },
        latency_seconds=0.002,
        chunk_size=12,
        usage_override=UsageMetrics(
            prompt_tokens=120,
            completion_tokens=40,
            total_tokens=160,
            estimated=False,
        ),
        pricing_table=pricing_table,
    )
    registry.register(fast_provider)

    # Non-streaming + omitted usage + unpriced (verifies missing != 0 across the pipeline)
    nonstream_provider = MockProvider(
        provider_id="mock_nonstream_unpriced",
        default_response=_fast_resp,
        models={
            "mock-nostream-v1": ProviderCapabilities(
                supports_streaming=False,
                supports_json_object=True,
                supports_json_schema=False,
                supports_tool_calling=False,
                supports_usage_in_stream=False,
                privacy_tier="standard_no_train",
            )
        },
        latency_seconds=0.004,
        omit_usage=True,
    )
    registry.register(nonstream_provider)

    # Flaky provider exercising TIMEOUT, RATE_LIMITED, and malformed JSON deterministically by case_id
    flaky_plan: dict[str, str | ProviderError] = {}
    for idx, c in enumerate(cases):
        if idx % 7 == 0:
            flaky_plan[c.case_id] = ProviderError(
                ProviderErrorCode.TIMEOUT,
                "Simulated deterministic timeout.",
                provider_id="mock_flaky_partial",
            )
        elif idx % 7 == 3:
            flaky_plan[c.case_id] = ProviderError(
                ProviderErrorCode.RATE_LIMITED,
                "Simulated deterministic 429 rate limit.",
                provider_id="mock_flaky_partial",
                http_status=429,
            )
        elif c.response_format_type in ("json_object", "json_schema") or c.criteria.json_spec is not None:
            flaky_plan[c.case_id] = "{malformed-json"
        else:
            flaky_plan[c.case_id] = fast_map.get(c.case_id, "ok")

    class _CaseKeyedFlakyMock(MockProvider):
        async def _resolve_case(self, req: InferenceRequest) -> str:
            cid = req.trace_id.replace("bench-", "", 1)
            outcome = flaky_plan.get(cid, "ok")
            if isinstance(outcome, ProviderError):
                raise outcome
            return outcome

        async def generate(self, req: InferenceRequest):
            text = await self._resolve_case(req)
            resp = await super().generate(req)
            return resp.__class__(**{**resp.__dict__, "content": text})

        async def stream(self, req: InferenceRequest):
            text = await self._resolve_case(req)
            caps = self._ensure_model_known(req.model)
            parts = [text[i : i + self._chunk_size] for i in range(0, len(text), self._chunk_size)] or [""]
            from app.providers.base import StreamChunk

            for part in parts:
                yield StreamChunk(delta_text=part, provider_id=self.provider_id, model=req.model)
                await asyncio.sleep(0)
            yield StreamChunk(
                delta_text="",
                finish_reason="stop",
                usage=self._build_usage(req, text) if caps.supports_usage_in_stream else None,
                provider_id=self.provider_id,
                model=req.model,
            )

    flaky_provider = _CaseKeyedFlakyMock(
        provider_id="mock_flaky_partial",
        default_response="ok",
        models={
            "mock-flaky-v1": ProviderCapabilities(
                supports_streaming=True,
                supports_json_object=True,
                supports_json_schema=False,
                supports_tool_calling=False,
                supports_usage_in_stream=False,
                privacy_tier="standard_no_train",
            )
        },
        latency_seconds=0.001,
    )
    registry.register(flaky_provider)

    targets = [
        ProviderTargetConfig(
            provider_id="mock_fast_priced",
            model="mock-fast-v1",
            adapter_type="mock",
            capabilities=fast_provider.get_capabilities("mock-fast-v1"),
            pricing=mock_rate,
            display_name="Mock Fast (streaming + synthetic rate)",
            notes="Offline fixture; synthetic pricing is NOT a real vendor price.",
        ),
        ProviderTargetConfig(
            provider_id="mock_nonstream_unpriced",
            model="mock-nostream-v1",
            adapter_type="mock",
            capabilities=nonstream_provider.get_capabilities("mock-nostream-v1"),
            pricing=None,
            display_name="Mock Non-Stream (missing usage/cost)",
            notes="Offline fixture exercising non-streaming fallback and None metrics.",
        ),
        ProviderTargetConfig(
            provider_id="mock_flaky_partial",
            model="mock-flaky-v1",
            adapter_type="mock",
            capabilities=flaky_provider.get_capabilities("mock-flaky-v1"),
            pricing=None,
            display_name="Mock Flaky (timeouts/429/bad JSON)",
            notes="Offline fixture exercising error and invalid-JSON accounting.",
        ),
    ]
    return registry, targets, pricing_table
