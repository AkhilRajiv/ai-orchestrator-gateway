"""Phase 3.1 unit tests: provider contracts, MockProvider, Decimal pricing, and multi-provider breaker."""

from __future__ import annotations

import asyncio
import unittest
from decimal import Decimal
from unittest.mock import patch

from pydantic import ValidationError

from app.circuit_breaker import CircuitBreaker
from app.providers import (
    BREAKER_TRIP_ERROR_CODES,
    FALLBACK_ELIGIBLE_ERROR_CODES,
    RETRYABLE_ERROR_CODES,
    ChatMessage,
    InferenceRequest,
    LLMProvider,
    MockProvider,
    ModelPricing,
    PricingTable,
    ProviderCapabilities,
    ProviderError,
    ProviderErrorCode,
    ResponseFormatSpec,
    UsageMetrics,
    estimate_cost_usd,
    is_pii_allowed_for_provider,
)


class _MultiKeyFakeRedis:
    """In-memory async Redis supporting the exact Lua scripts in app.circuit_breaker."""

    def __init__(self) -> None:
        self.kv: dict[str, str] = {}
        self.lock = asyncio.Lock()

    async def get(self, key: str):
        return self.kv.get(key)

    async def eval(self, script: str, numkeys: int, *args):
        async with self.lock:
            keys = list(args[:numkeys])
            argv = list(args[numkeys:])
            if "raw_cooldown" in script:
                state_key, cooldown_key, probe_key = keys
                now, _probe_ttl = float(argv[0]), int(argv[1])
                state = self.kv.get(state_key)
                if not state or state == "CLOSED":
                    return 0
                if state == "OPEN":
                    raw_cd = self.kv.get(cooldown_key)
                    if raw_cd is None or now >= float(raw_cd):
                        self.kv[state_key] = "HALF-OPEN"
                        self.kv[probe_key] = "1"
                        return 0
                    return 1
                if state == "HALF-OPEN":
                    if probe_key in self.kv:
                        return 1
                    self.kv[probe_key] = "1"
                    return 0
                return 0

            if "window_seconds" in script:
                state_key, breaker_key, cooldown_key, probe_key = keys
                threshold, cooldown_target = int(argv[0]), argv[1]
                state = self.kv.get(state_key) or "CLOSED"
                if state == "HALF-OPEN":
                    self.kv[state_key] = "OPEN"
                    self.kv[cooldown_key] = cooldown_target
                    self.kv.pop(breaker_key, None)
                    self.kv.pop(probe_key, None)
                    return "OPEN"
                if state == "OPEN":
                    self.kv.setdefault(cooldown_key, cooldown_target)
                    return "OPEN"
                failures = int(self.kv.get(breaker_key, "0")) + 1
                self.kv[breaker_key] = str(failures)
                if failures >= threshold:
                    self.kv[state_key] = "OPEN"
                    self.kv[cooldown_key] = cooldown_target
                    self.kv.pop(breaker_key, None)
                    self.kv.pop(probe_key, None)
                    return "OPEN"
                return "CLOSED"

            if "prev" in script:
                state_key, breaker_key, cooldown_key, probe_key = keys
                prev = self.kv.get(state_key) or "CLOSED"
                self.kv[state_key] = "CLOSED"
                self.kv.pop(breaker_key, None)
                self.kv.pop(cooldown_key, None)
                self.kv.pop(probe_key, None)
                return prev

            raise AssertionError("Unexpected Lua script")


def _sample_request(model: str = "mock-default", stream: bool = False) -> InferenceRequest:
    return InferenceRequest(
        messages=(
            ChatMessage(role="system", content="You are helpful."),
            ChatMessage(role="user", content="Explain circuit breakers briefly."),
        ),
        model=model,
        temperature=0.3,
        max_tokens=256,
        stream=stream,
        request_id="req_123",
        trace_id="trace_abc",
    )


class TestProviderContractsAndErrors(unittest.TestCase):
    def test_mock_provider_satisfies_llm_provider_protocol(self):
        provider = MockProvider()
        self.assertIsInstance(provider, LLMProvider)

    def test_request_and_response_format_validation(self):
        with self.assertRaises(ValidationError):
            InferenceRequest(messages=(), model="m1")
        with self.assertRaises(ValidationError):
            InferenceRequest(
                messages=(ChatMessage(role="user", content="hi"),),
                model="m1",
                temperature=2.5,
            )
        with self.assertRaises(ValidationError):
            ResponseFormatSpec(type="json_schema", json_schema=None)
        with self.assertRaises(ValidationError):
            ResponseFormatSpec(type="json_object", json_schema={"type": "object"})

        ok = ResponseFormatSpec(
            type="json_schema",
            schema_name="reply",
            json_schema={"type": "object", "properties": {"answer": {"type": "string"}}},
        )
        self.assertEqual(ok.type, "json_schema")

    def test_error_taxonomy_retry_fallback_and_breaker_policy(self):
        self.assertEqual(len(ProviderErrorCode), 11)

        # Availability errors trip breaker, retry, and fallback
        for code in (ProviderErrorCode.TIMEOUT, ProviderErrorCode.PROVIDER_UNAVAILABLE):
            err = ProviderError(code, "upstream failure", provider_id="p1", http_status=503)
            self.assertIn(code, RETRYABLE_ERROR_CODES)
            self.assertIn(code, FALLBACK_ELIGIBLE_ERROR_CODES)
            self.assertIn(code, BREAKER_TRIP_ERROR_CODES)
            self.assertTrue(err.retryable)
            self.assertTrue(err.fallback_eligible)
            self.assertTrue(err.trips_circuit_breaker)
            self.assertEqual(str(err), f"[p1:{code.value} http=503] upstream failure")

        # Caller/auth/cancellation errors NEVER trip breaker or retry
        for code in (
            ProviderErrorCode.AUTH_ERROR,
            ProviderErrorCode.CONTEXT_LENGTH_EXCEEDED,
            ProviderErrorCode.INVALID_REQUEST,
            ProviderErrorCode.CONTENT_FILTERED,
            ProviderErrorCode.CANCELLED,
        ):
            err = ProviderError(code, "non-transient", provider_id="p1")
            self.assertFalse(err.retryable)
            self.assertFalse(err.trips_circuit_breaker)

        # Rate limits & model-not-found are fallback-eligible without falsely tripping outage breaker
        rl = ProviderError(ProviderErrorCode.RATE_LIMITED, "429", retry_after_seconds=2.0)
        self.assertTrue(rl.retryable)
        self.assertTrue(rl.fallback_eligible)
        self.assertFalse(rl.trips_circuit_breaker)

        mnf = ProviderError(ProviderErrorCode.MODEL_NOT_FOUND, "404")
        self.assertFalse(mnf.retryable)
        self.assertTrue(mnf.fallback_eligible)
        self.assertFalse(mnf.trips_circuit_breaker)

    def test_pii_privacy_tier_gate(self):
        local_caps = ProviderCapabilities(privacy_tier="local_private")
        zdr_caps = ProviderCapabilities(privacy_tier="zdr_verified")
        std_caps = ProviderCapabilities(privacy_tier="standard_no_train")
        train_caps = ProviderCapabilities(privacy_tier="training_allowed")

        self.assertTrue(is_pii_allowed_for_provider(local_caps, zdr_approved_by_policy=False))
        self.assertFalse(is_pii_allowed_for_provider(zdr_caps, zdr_approved_by_policy=False))
        self.assertTrue(is_pii_allowed_for_provider(zdr_caps, zdr_approved_by_policy=True))
        self.assertFalse(is_pii_allowed_for_provider(std_caps, zdr_approved_by_policy=True))
        self.assertFalse(is_pii_allowed_for_provider(train_caps, zdr_approved_by_policy=True))


class TestMockProvider(unittest.TestCase):
    def test_deterministic_responses_usage_and_no_prompt_leak_in_call_log(self):
        table = PricingTable({
            ("mock", "mock-pro"): ModelPricing(
                input_per_million=Decimal("1.00"),
                output_per_million=Decimal("2.00"),
            )
        })
        provider = MockProvider(
            responses=["first answer", lambda req: f"echo:{req.model}"],
            models={
                "mock-pro": ProviderCapabilities(
                    supports_streaming=True,
                    supports_json_schema=True,
                    supports_usage_in_stream=True,
                    privacy_tier="zdr_verified",
                )
            },
            usage_override=UsageMetrics(prompt_tokens=1000, completion_tokens=500, total_tokens=1500),
            pricing_table=table,
        )
        req = _sample_request(model="mock-pro")
        r1 = asyncio.run(provider.generate(req))
        r2 = asyncio.run(provider.generate(req))
        self.assertEqual(r1.content, "first answer")
        self.assertEqual(r2.content, "echo:mock-pro")
        self.assertEqual(r1.request_id, "req_123")
        self.assertEqual(r1.trace_id, "trace_abc")
        self.assertIsNotNone(r1.usage)
        assert r1.usage is not None
        self.assertEqual(r1.usage.estimated_cost_usd, Decimal("0.00200000"))
        # Call metadata must never retain raw prompt content
        self.assertNotIn("Explain circuit breakers", str(provider.calls))

    def test_streaming_chunks_usage_and_simulated_cancellation(self):
        provider = MockProvider(
            default_response="Hello streaming world!",
            chunk_size=6,
            models={
                "s1": ProviderCapabilities(
                    supports_streaming=True,
                    supports_usage_in_stream=True,
                ),
                "no-stream": ProviderCapabilities(supports_streaming=False),
            },
        )

        async def _collect(model: str):
            out = []
            async for chunk in provider.stream(_sample_request(model=model, stream=True)):
                out.append(chunk)
            return out

        chunks = asyncio.run(_collect("s1"))
        combined = "".join(c.delta_text for c in chunks)
        self.assertEqual(combined, "Hello streaming world!")
        self.assertEqual(chunks[-1].finish_reason, "stop")
        self.assertIsNotNone(chunks[-1].usage)

        with self.assertRaises(ProviderError) as err_ns:
            asyncio.run(_collect("no-stream"))
        self.assertEqual(err_ns.exception.code, ProviderErrorCode.INVALID_REQUEST)

        cancelling = MockProvider(
            default_response="abcdefghijklmnopqrstuvwxyz",
            chunk_size=4,
            cancel_after_chunks=2,
            models={"s1": ProviderCapabilities(supports_streaming=True)},
        )
        seen: list[str] = []

        async def _run_cancel():
            async for ch in cancelling.stream(_sample_request(model="s1", stream=True)):
                seen.append(ch.delta_text)

        with self.assertRaises(ProviderError) as err_cancel:
            asyncio.run(_run_cancel())
        self.assertEqual(err_cancel.exception.code, ProviderErrorCode.CANCELLED)
        self.assertEqual(len(seen), 2)

    def test_failures_omit_usage_health_and_close(self):
        provider = MockProvider(
            failures=[ProviderError(ProviderErrorCode.TIMEOUT, "timed out", provider_id="mock")],
            omit_usage=True,
        )
        with self.assertRaises(ProviderError) as err:
            asyncio.run(provider.generate(_sample_request()))
        self.assertEqual(err.exception.code, ProviderErrorCode.TIMEOUT)

        # Next call succeeds with omitted usage -> None
        ok = asyncio.run(provider.generate(_sample_request()))
        self.assertIsNone(ok.usage)

        health_ok = asyncio.run(provider.health_check())
        self.assertEqual(health_ok.status, "healthy")

        asyncio.run(provider.close())
        health_closed = asyncio.run(provider.health_check())
        self.assertEqual(health_closed.status, "unavailable")
        with self.assertRaises(ProviderError):
            asyncio.run(provider.generate(_sample_request()))


class TestPricingUtilities(unittest.TestCase):
    def test_decimal_pricing_normal_cached_and_rounding(self):
        pricing = ModelPricing(
            input_per_million=Decimal("0.15"),
            output_per_million=Decimal("0.60"),
            cached_input_per_million=Decimal("0.075"),
        )
        # 1,000 uncached in (0.00015) + 1,000 cached in (0.000075) + 500 out (0.0003) = 0.000525
        usage = UsageMetrics(prompt_tokens=2000, cached_tokens=1000, completion_tokens=500, total_tokens=2500)
        cost = estimate_cost_usd(usage, pricing)
        self.assertEqual(cost, Decimal("0.00052500"))
        self.assertIsInstance(cost, Decimal)

        # Cached tokens > prompt_tokens clamped safely (never negative uncached cost)
        over_cached = UsageMetrics(prompt_tokens=1000, cached_tokens=5000, completion_tokens=0, total_tokens=1000)
        self.assertEqual(estimate_cost_usd(over_cached, pricing), Decimal("0.00007500"))

        # Rounding to 8 decimal places (ROUND_HALF_UP)
        tiny_pricing = ModelPricing(input_per_million=Decimal("0.333333"), output_per_million=Decimal("0"))
        tiny_usage = UsageMetrics(prompt_tokens=1, completion_tokens=0, total_tokens=1)
        self.assertEqual(estimate_cost_usd(tiny_usage, tiny_pricing), Decimal("0.00000033"))

        half_up_pricing = ModelPricing(input_per_million=Decimal("0.005"), output_per_million=Decimal("0"))
        self.assertEqual(estimate_cost_usd(tiny_usage, half_up_pricing), Decimal("0.00000001"))

    def test_unknown_pricing_and_missing_usage_return_none(self):
        table = PricingTable()  # Empty by default — zero hardcoded speculative prices
        usage = UsageMetrics(prompt_tokens=100, completion_tokens=50, total_tokens=150)
        self.assertIsNone(table.estimate_cost("any_provider", "any_model", usage))
        self.assertIsNone(estimate_cost_usd(usage, None))
        self.assertIsNone(
            estimate_cost_usd(None, ModelPricing(input_per_million=Decimal("1"), output_per_million=Decimal("2")))
        )

        with self.assertRaises(ValueError):
            ModelPricing(input_per_million=Decimal("-0.1"), output_per_million=Decimal("1"))
        with self.assertRaises(ValueError):
            UsageMetrics(prompt_tokens=-1)


class TestGeneralizedCircuitBreaker(unittest.TestCase):
    def test_legacy_groq_keys_preserved_and_invalid_provider_id_rejected(self):
        redis = _MultiKeyFakeRedis()
        groq_cb = CircuitBreaker(redis)
        self.assertEqual(groq_cb.provider_id, "groq")
        self.assertEqual(groq_cb.state_key, "circuit_breaker:groq:state")
        self.assertEqual(groq_cb.breaker_key, "circuit_breaker:groq:failures")
        self.assertEqual(groq_cb.cooldown_key, "circuit_breaker:groq:cooldown_until")
        self.assertEqual(groq_cb.probe_key, "circuit_breaker:groq:probe_lock")

        with self.assertRaises(ValueError):
            CircuitBreaker(redis, provider_id="bad:id with spaces")

    def test_multi_provider_isolation_and_no_legacy_gauge_clobber(self):
        redis = _MultiKeyFakeRedis()
        cb_a = CircuitBreaker(redis, failure_threshold=2, cooldown_seconds=60, provider_id="provider_a")
        cb_b = CircuitBreaker(redis, failure_threshold=2, cooldown_seconds=60, provider_id="provider_b")
        cb_groq = CircuitBreaker(redis, failure_threshold=2, cooldown_seconds=60, provider_id="groq")

        self.assertEqual(cb_a.state_key, "cb:provider_a:state")
        self.assertEqual(cb_b.state_key, "cb:provider_b:state")

        async def _scenario():
            with patch("app.circuit_breaker.record_circuit_breaker_metric") as mock_gauge:
                # Trip provider_a -> provider_b and groq remain CLOSED; legacy Groq gauge untouched
                await cb_a.record_failure()
                self.assertEqual(await cb_a.record_failure(), "OPEN")
                self.assertTrue(await cb_a.is_open())
                self.assertFalse(await cb_b.is_open())
                self.assertFalse(await cb_groq.is_open())
                self.assertEqual(await cb_a.get_state(), "OPEN")
                self.assertEqual(await cb_b.get_state(), "CLOSED")
                mock_gauge.assert_not_called()

                # Legacy Groq breaker still writes the legacy gauge
                await cb_groq.get_state()
                mock_gauge.assert_called_once_with("CLOSED")

        asyncio.run(_scenario())


if __name__ == "__main__":
    unittest.main()
