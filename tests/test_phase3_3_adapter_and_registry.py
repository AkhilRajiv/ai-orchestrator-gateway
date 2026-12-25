"""Phase 3.3 tests: OpenAICompatibleAdapter, SSRF/URL security, ProviderRegistry, and routing policy.

Zero live network calls, zero real credentials, zero external provider dependencies.
"""

from __future__ import annotations

import asyncio
import json
import os
import unittest
from decimal import Decimal
from unittest.mock import patch

import httpx

from app.providers import (
    ChatMessage,
    InferenceRequest,
    LLMProvider,
    MockProvider,
    ModelPricing,
    OpenAICompatibleAdapter,
    PolicyRequest,
    PricingTable,
    ProviderCapabilities,
    ProviderError,
    ProviderErrorCode,
    ProviderHealth,
    ProviderRegistry,
    ResponseFormatSpec,
    can_fallback_after_error,
    resolve_secret_from_env,
    select_provider_candidates,
    validate_provider_base_url,
    validate_secret_env_ref,
)


def _req(
    model: str = "test-model",
    *,
    stream: bool = False,
    response_format: ResponseFormatSpec | None = None,
    tools: tuple[dict, ...] = (),
) -> InferenceRequest:
    return InferenceRequest(
        messages=(
            ChatMessage(role="system", content="You are concise."),
            ChatMessage(role="user", content="Hello adapter!"),
        ),
        model=model,
        temperature=0.2,
        max_tokens=128,
        stream=stream,
        response_format=response_format or ResponseFormatSpec(),
        tools=tools,
        request_id="req_33",
        trace_id="trace_33",
    )


class _AsyncSSEByteStream(httpx.AsyncByteStream):
    def __init__(self, chunks: list[bytes], *, track_close: list[bool] | None = None):
        self._chunks = chunks
        self._track_close = track_close

    async def __aiter__(self):
        for ch in self._chunks:
            yield ch
            await asyncio.sleep(0)

    async def aclose(self) -> None:
        if self._track_close is not None:
            self._track_close.append(True)


class TestSecurityAndUrlValidation(unittest.TestCase):
    def test_base_url_validation_and_ssrf_rejection(self):
        # Valid HTTPS URL normalized (trailing slash trimmed)
        self.assertEqual(
            validate_provider_base_url("https://api.example.com/v1/"),
            "https://api.example.com/v1",
        )
        # HTTP rejected by default
        with self.assertRaises(ValueError):
            validate_provider_base_url("http://api.example.com/v1")
        # HTTP allowed ONLY for loopback when explicitly enabled in dev/test
        self.assertEqual(
            validate_provider_base_url(
                "http://127.0.0.1:8080/v1",
                app_env="development",
                allow_http_local=True,
            ),
            "http://127.0.0.1:8080/v1",
        )
        # URL credentials, query strings, fragments, and bad schemes rejected
        for bad in (
            "https://user:pass@api.example.com/v1",
            "https://api.example.com/v1?key=123",
            "https://api.example.com/v1#frag",
            "ftp://api.example.com/v1",
            "file:///etc/passwd",
            "",
        ):
            with self.assertRaises(ValueError, msg=f"Should reject {bad}"):
                validate_provider_base_url(bad)

        # Private / link-local / cloud-metadata / loopback IPs rejected by default & in production
        for ssrf in (
            "https://127.0.0.1/v1",
            "https://localhost/v1",
            "https://169.254.169.254/latest/meta-data",
            "https://10.0.0.5/v1",
            "https://172.16.0.10/v1",
            "https://192.168.1.1/v1",
            "https://0.0.0.0/v1",
            "https://[::1]/v1",
        ):
            with self.assertRaises(ValueError, msg=f"Should reject SSRF {ssrf}"):
                validate_provider_base_url(ssrf, app_env="production")

        # Explicitly approved internal host:port permitted in prod if allowlisted
        self.assertEqual(
            validate_provider_base_url(
                "http://local-worker:8080/v1",
                app_env="production",
                allow_http_local=True,
                allowed_private_hosts=("local-worker:8080",),
            ),
            "http://local-worker:8080/v1",
        )

    def test_secret_env_ref_allowlist(self):
        self.assertEqual(validate_secret_env_ref("GROQ_API_KEY"), "GROQ_API_KEY")
        self.assertIsNone(validate_secret_env_ref(None))

        for forbidden in ("DATABASE_URL", "CSRF_SECRET_KEY", "ADMIN_API_KEY", "AWS_SECRET_ACCESS_KEY", "bad-name"):
            with self.assertRaises(ValueError, msg=f"Should reject {forbidden}"):
                validate_secret_env_ref(forbidden)

        with patch.dict(os.environ, {"GEMINI_API_KEY": "fake-unit-test-token"}, clear=False):
            self.assertEqual(resolve_secret_from_env("GEMINI_API_KEY"), "fake-unit-test-token")
        with self.assertRaises(ValueError):
            resolve_secret_from_env("DATABASE_URL")


class TestOpenAICompatibleAdapter(unittest.TestCase):
    def _adapter(self, handler, *, models=None, pricing=None, max_retries=0, max_response_bytes=2 * 1024 * 1024):
        return OpenAICompatibleAdapter(
            provider_id="compat_test",
            base_url="https://api.example.com/v1",
            api_key="sk-unit-test-secret-do-not-expose",
            models=models
            or {
                "test-model": ProviderCapabilities(
                    supports_streaming=True,
                    supports_json_object=True,
                    supports_json_schema=True,
                    supports_tool_calling=True,
                    supports_tools_with_json_schema=False,
                    supports_usage_in_stream=True,
                    max_output_tokens=256,
                    privacy_tier="standard_no_train",
                )
            },
            pricing_table=pricing,
            max_retries=max_retries,
            max_response_bytes=max_response_bytes,
            transport=httpx.MockTransport(handler),
        )

    def test_protocol_conformance_and_secret_safe_repr(self):
        adapter = self._adapter(lambda _r: httpx.Response(200, json={}))
        self.assertIsInstance(adapter, LLMProvider)
        self.assertNotIn("sk-unit-test-secret", repr(adapter))
        self.assertIn("auth_configured=True", repr(adapter))
        asyncio.run(adapter.close())

    def test_non_streaming_success_usage_and_cost(self):
        seen_payloads: list[dict] = []

        def _handler(request: httpx.Request) -> httpx.Response:
            seen_payloads.append(json.loads(request.content.decode("utf-8")))
            return httpx.Response(
                200,
                json={
                    "id": "cmpl_1",
                    "model": "test-model",
                    "choices": [
                        {
                            "index": 0,
                            "finish_reason": "stop",
                            "message": {
                                "role": "assistant",
                                "content": "Hello back!",
                                "tool_calls": [{"id": "tc_1", "type": "function"}],
                            },
                        }
                    ],
                    "usage": {
                        "prompt_tokens": 1000,
                        "completion_tokens": 200,
                        "prompt_tokens_details": {"cached_tokens": 400},
                        "thoughts_token_count": 50,
                        "total_tokens": 1200,
                    },
                },
            )

        pricing = PricingTable({
            ("compat_test", "test-model"): ModelPricing(
                input_per_million=Decimal("1.00"),
                output_per_million=Decimal("2.00"),
                cached_input_per_million=Decimal("0.50"),
            )
        })
        adapter = self._adapter(_handler, pricing=pricing)
        resp = asyncio.run(adapter.generate(_req()))
        asyncio.run(adapter.close())

        self.assertEqual(resp.content, "Hello back!")
        self.assertEqual(resp.provider_id, "compat_test")
        self.assertEqual(resp.request_id, "req_33")
        self.assertEqual(len(resp.tool_calls), 1)
        self.assertIsNotNone(resp.usage)
        assert resp.usage is not None
        # 600 uncached in (0.0006) + 400 cached in (0.0002) + 250 out incl. thoughts (0.0005) = 0.0013
        self.assertEqual(resp.usage.completion_tokens, 250)
        self.assertEqual(resp.usage.estimated_cost_usd, Decimal("0.00130000"))
        self.assertEqual(seen_payloads[0]["max_tokens"], 128)

    def test_streaming_sse_done_malformed_and_inline_error(self):
        raw_sse = [
            b": keep-alive comment\n\n",
            b'data: {"choices":[{"delta":{"content":"Hel"}}]}\n\n',
            b'data: {"choices":[{"delta":{"content":"lo"}}]}\n\n',
            b"data: {not-valid-json}\n\n",
            b'data: {"error":{"message":"upstream hiccup"}}\n\n',
            b'data: {"choices":[{"delta":{},"finish_reason":"stop"}],"usage":{"prompt_tokens":10,"completion_tokens":2,"total_tokens":12}}\n\n',
            b"data: [DONE]\n\n",
        ]
        seen_stream_opts: list[dict] = []

        def _handler(request: httpx.Request) -> httpx.Response:
            seen_stream_opts.append(json.loads(request.content.decode("utf-8")))
            return httpx.Response(
                200,
                headers={"Content-Type": "text/event-stream"},
                stream=_AsyncSSEByteStream(raw_sse),
            )

        adapter = self._adapter(_handler)

        async def _collect():
            out = []
            async for ch in adapter.stream(_req(stream=True)):
                out.append(ch)
            await adapter.close()
            return out

        chunks = asyncio.run(_collect())
        self.assertEqual(seen_stream_opts[0].get("stream_options"), {"include_usage": True})
        self.assertEqual("".join(c.delta_text for c in chunks), "Hello")
        errs = [c.error for c in chunks if c.error is not None]
        self.assertEqual(len(errs), 2)
        self.assertEqual(errs[0].code, ProviderErrorCode.INVALID_RESPONSE)
        self.assertEqual(errs[1].code, ProviderErrorCode.PROVIDER_UNAVAILABLE)
        self.assertEqual(chunks[-1].finish_reason, "stop")
        self.assertIsNotNone(chunks[-1].usage)

    def test_stream_cancellation_closes_upstream_connection(self):
        closed_flags: list[bool] = []
        raw_sse = [
            b'data: {"choices":[{"delta":{"content":"a"}}]}\n\n',
            b'data: {"choices":[{"delta":{"content":"b"}}]}\n\n',
            b'data: {"choices":[{"delta":{"content":"c"}}]}\n\n',
        ]

        def _handler(_request: httpx.Request) -> httpx.Response:
            return httpx.Response(
                200,
                headers={"Content-Type": "text/event-stream"},
                stream=_AsyncSSEByteStream(raw_sse, track_close=closed_flags),
            )

        adapter = self._adapter(_handler)

        async def _run():
            agen = adapter.stream(_req(stream=True))
            first = await agen.__anext__()
            self.assertEqual(first.delta_text, "a")
            await agen.aclose()
            await adapter.close()

        asyncio.run(_run())
        self.assertTrue(closed_flags, "Upstream stream connection must be closed on early cancel/aclose")

    def test_error_normalization_retry_after_and_redaction(self):
        cases = [
            (401, {}, {"error": {"message": "Bad key gsk_secret1234567890"}}, ProviderErrorCode.AUTH_ERROR, None),
            (404, {}, {"error": {"code": "model_not_found", "message": "missing"}}, ProviderErrorCode.MODEL_NOT_FOUND, None),
            (429, {"Retry-After": "3"}, {"error": {"message": "rate limit"}}, ProviderErrorCode.RATE_LIMITED, 3.0),
            (429, {}, {"error": {"code": "insufficient_quota", "message": "billing cap"}}, ProviderErrorCode.QUOTA_EXCEEDED, None),
            (400, {}, {"error": {"message": "maximum context length exceeded"}}, ProviderErrorCode.CONTEXT_LENGTH_EXCEEDED, None),
            (400, {}, {"error": {"message": "content_filter triggered"}}, ProviderErrorCode.CONTENT_FILTERED, None),
            (400, {}, {"error": {"message": "bad param"}}, ProviderErrorCode.INVALID_REQUEST, None),
            (503, {"Retry-After": "5"}, {"error": {"message": "overloaded"}}, ProviderErrorCode.PROVIDER_UNAVAILABLE, 5.0),
        ]
        for status, hdrs, body, expected_code, expected_ra in cases:
            adapter = self._adapter(lambda _r, s=status, h=hdrs, b=body: httpx.Response(s, headers=h, json=b))
            with self.assertRaises(ProviderError) as ctx:
                asyncio.run(adapter.generate(_req()))
            asyncio.run(adapter.close())
            self.assertEqual(ctx.exception.code, expected_code, msg=f"status={status} body={body}")
            if expected_ra is not None:
                self.assertEqual(ctx.exception.retry_after_seconds, expected_ra)
            self.assertNotIn("gsk_secret1234567890", str(ctx.exception))

        # Response size limit enforcement
        oversized = self._adapter(
            lambda _r: httpx.Response(200, content=b"x" * 2048),
            max_response_bytes=1024,
        )
        with self.assertRaises(ProviderError) as err_sz:
            asyncio.run(oversized.generate(_req()))
        asyncio.run(oversized.close())
        self.assertEqual(err_sz.exception.code, ProviderErrorCode.INVALID_RESPONSE)

        # Timeout error mapping
        def _timeout(_r):
            raise httpx.ReadTimeout("timed out")

        to_adapter = self._adapter(_timeout)
        with self.assertRaises(ProviderError) as err_to:
            asyncio.run(to_adapter.generate(_req()))
        asyncio.run(to_adapter.close())
        self.assertEqual(err_to.exception.code, ProviderErrorCode.TIMEOUT)

    def test_capability_preflight_blocks_tools_plus_json_schema(self):
        adapter = self._adapter(lambda _r: httpx.Response(200, json={}))
        with self.assertRaises(ProviderError) as err:
            asyncio.run(
                adapter.generate(
                    _req(
                        response_format=ResponseFormatSpec(
                            type="json_schema",
                            json_schema={"type": "object"},
                        ),
                        tools=({"type": "function", "function": {"name": "f"}},),
                    )
                )
            )
        asyncio.run(adapter.close())
        self.assertEqual(err.exception.code, ProviderErrorCode.INVALID_REQUEST)

    def test_extra_headers_blocks_authorization_override(self):
        with self.assertRaises(ValueError):
            OpenAICompatibleAdapter(
                provider_id="x",
                base_url="https://api.example.com/v1",
                extra_headers={"Authorization": "Bearer evil"},
                transport=httpx.MockTransport(lambda _r: httpx.Response(200, json={})),
            )


class TestRegistryAndRoutingPolicy(unittest.TestCase):
    def test_registry_duplicate_lifecycle_and_safe_description(self):
        reg = ProviderRegistry()
        p1 = MockProvider(provider_id="p1")
        p2 = MockProvider(provider_id="p2")
        reg.register(p1)
        reg.register(p2)
        self.assertEqual(reg.list_provider_ids(), ["p1", "p2"])
        self.assertIn("p1", reg)
        with self.assertRaises(ValueError):
            reg.register(MockProvider(provider_id="p1"))
        with self.assertRaises(ValueError):
            reg.register(MockProvider(provider_id="P1"))

        desc = reg.describe_providers()
        self.assertEqual(desc[0]["provider_id"], "p1")
        self.assertNotIn("api_key", str(desc))

        self.assertTrue(asyncio.run(reg.remove("p1")))
        self.assertTrue(p1.closed)
        self.assertFalse(asyncio.run(reg.remove("missing")))

        asyncio.run(reg.close_all())
        self.assertTrue(p2.closed)
        self.assertEqual(len(reg), 0)

    def test_policy_preferred_fallback_privacy_capabilities_and_health(self):
        reg = ProviderRegistry()
        reg.register(
            MockProvider(
                provider_id="std_cloud",
                models={
                    "m1": ProviderCapabilities(
                        supports_streaming=True,
                        supports_json_schema=True,
                        privacy_tier="standard_no_train",
                    )
                },
            )
        )
        reg.register(
            MockProvider(
                provider_id="zdr_cloud",
                models={
                    "m1": ProviderCapabilities(
                        supports_streaming=False,
                        supports_json_schema=True,
                        privacy_tier="zdr_verified",
                    )
                },
            )
        )
        reg.register(
            MockProvider(
                provider_id="local_priv",
                models={
                    "m1": ProviderCapabilities(
                        supports_streaming=True,
                        supports_json_schema=False,
                        privacy_tier="local_private",
                    )
                },
            )
        )

        # Normal non-PII preferred order
        d1 = select_provider_candidates(
            reg,
            PolicyRequest(
                model="m1",
                preferred_provider_id="std_cloud",
                fallback_provider_ids=("zdr_cloud", "local_priv", "missing_p"),
                require_streaming=True,
            ),
        )
        self.assertEqual(d1.selected_provider_id, "std_cloud")
        self.assertEqual(d1.ordered_candidates, ("std_cloud", "local_priv"))
        rej_map = {r.provider_id: r.reason for r in d1.rejections}
        self.assertEqual(rej_map["zdr_cloud"], "streaming_unsupported")
        self.assertEqual(rej_map["missing_p"], "not_registered")

        # PII WITHOUT ZDR approval -> ONLY local_private allowed
        d_pii_strict = select_provider_candidates(
            reg,
            PolicyRequest(
                model="m1",
                preferred_provider_id="std_cloud",
                fallback_provider_ids=("zdr_cloud", "local_priv"),
                has_pii=True,
                zdr_approved_by_policy=False,
            ),
        )
        self.assertEqual(d_pii_strict.selected_provider_id, "local_priv")
        self.assertEqual(d_pii_strict.ordered_candidates, ("local_priv",))

        # PII WITH explicit ZDR policy approval -> zdr_cloud + local_priv allowed, std_cloud STILL denied
        d_pii_zdr = select_provider_candidates(
            reg,
            PolicyRequest(
                model="m1",
                preferred_provider_id="std_cloud",
                fallback_provider_ids=("zdr_cloud", "local_priv"),
                has_pii=True,
                zdr_approved_by_policy=True,
            ),
        )
        self.assertEqual(d_pii_zdr.ordered_candidates, ("zdr_cloud", "local_priv"))

        # Open breaker & unavailable health exclude candidates deterministically
        d_health = select_provider_candidates(
            reg,
            PolicyRequest(
                model="m1",
                preferred_provider_id="std_cloud",
                fallback_provider_ids=("zdr_cloud", "local_priv"),
                open_breaker_providers=frozenset({"std_cloud"}),
                provider_health={
                    "zdr_cloud": ProviderHealth(provider_id="zdr_cloud", status="unavailable")
                },
            ),
        )
        self.assertEqual(d_health.selected_provider_id, "local_priv")

        # Fallback error rules & no fallback after streaming starts
        self.assertTrue(
            can_fallback_after_error(ProviderError(ProviderErrorCode.RATE_LIMITED, "429"), stream_started=False)
        )
        self.assertFalse(
            can_fallback_after_error(ProviderError(ProviderErrorCode.RATE_LIMITED, "429"), stream_started=True)
        )
        self.assertFalse(
            can_fallback_after_error(ProviderError(ProviderErrorCode.INVALID_REQUEST, "400"), stream_started=False)
        )
        self.assertFalse(
            can_fallback_after_error(ProviderError(ProviderErrorCode.CANCELLED, "cancel"), stream_started=False)
        )


if __name__ == "__main__":
    unittest.main()
