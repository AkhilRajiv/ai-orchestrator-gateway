"""Phase 3.3.2 regression tests for every finding reproduced in the Phase 3.3.1 audit."""

from __future__ import annotations

import asyncio
import unittest

import httpx

from app.providers import (
    ChatMessage,
    InferenceRequest,
    MockProvider,
    OpenAICompatibleAdapter,
    ProviderCapabilities,
    ProviderError,
    ProviderErrorCode,
    ProviderRegistry,
    can_fallback_after_error,
    validate_extra_headers,
    validate_provider_base_url,
    validate_secret_env_ref,
)


def _req(*, stream: bool = False) -> InferenceRequest:
    return InferenceRequest(
        messages=(ChatMessage(role="user", content="hello"),),
        model="m1",
        stream=stream,
    )


class _AsyncChunks(httpx.AsyncByteStream):
    def __init__(self, items: list[bytes]):
        self._items = items

    async def __aiter__(self):
        for item in self._items:
            yield item
            await asyncio.sleep(0)


class TestPhase332SsrfAndHeaders(unittest.TestCase):
    def test_alternate_ipv4_localhost_and_cgnat_rejected(self):
        blocked = (
            "https://2130706433/v1",
            "https://0x7f000001/v1",
            "https://0177.0.0.1/v1",
            "https://127.1/v1",
            "https://127.0.1/v1",
            "https://localhost./v1",
            "https://foo.localhost/v1",
            "https://100.64.0.1/v1",
            "https://[::ffff:127.0.0.1]/v1",
            "https://[::ffff:169.254.169.254]/v1",
            "https://[fe80::1%25eth0]/v1",
            "https://[fd00:ec2::254]/v1",
        )
        for url in blocked:
            with self.assertRaises(ValueError, msg=f"Must reject {url}"):
                validate_provider_base_url(url, app_env="production")

        with self.assertRaises(ValueError):
            validate_provider_base_url("http://localhost./v1", app_env="development", allow_http_local=True)
        with self.assertRaises(ValueError):
            validate_provider_base_url("http://foo.localhost/v1", app_env="development", allow_http_local=True)

    def test_port_scoped_allowlist_and_no_http_to_public_hosts_in_prod(self):
        # Allowlisted host:port permits ONLY that exact port
        self.assertEqual(
            validate_provider_base_url(
                "http://local-worker:8080/v1",
                app_env="production",
                allow_http_local=True,
                allowed_private_hosts=("local-worker:8080",),
            ),
            "http://local-worker:8080/v1",
        )
        with self.assertRaises(ValueError):
            validate_provider_base_url(
                "http://local-worker:22/v1",
                app_env="production",
                allow_http_local=True,
                allowed_private_hosts=("local-worker:8080",),
            )
        # Bare hostname without port rejected
        with self.assertRaises(ValueError):
            validate_provider_base_url(
                "http://local-worker:8080/v1",
                app_env="production",
                allow_http_local=True,
                allowed_private_hosts=("local-worker",),
            )
        # Plaintext HTTP to public host rejected in production even if allowlisted
        with self.assertRaises(ValueError):
            validate_provider_base_url(
                "http://api.example.com/v1",
                app_env="production",
                allow_http_local=True,
                allowed_private_hosts=("api.example.com:80",),
            )

    def test_unsafe_extra_headers_rejected(self):
        for hdr in (
            {"Transfer-Encoding": "chunked"},
            {"Cookie": "aog_session=stolen"},
            {"Content-Type": "text/plain"},
            {"Connection": "keep-alive"},
            {"Keep-Alive": "timeout=5"},
            {"TE": "trailers"},
            {"Upgrade": "h2c"},
            {"Authorization": "Bearer evil"},
        ):
            with self.assertRaises(ValueError, msg=f"Must reject {hdr}"):
                validate_extra_headers(hdr)

    def test_secret_env_ref_rejects_surrounding_whitespace(self):
        for bad in ("GROQ_API_KEY\n", " GROQ_API_KEY", "GROQ_API_KEY "):
            with self.assertRaises(ValueError, msg=f"Must reject {bad!r}"):
                validate_secret_env_ref(bad)

    def test_registry_rejects_unnormalized_provider_ids(self):
        reg = ProviderRegistry()
        for bad_id in ("  myprov  ", "MyProv", "bad:id", ""):
            with self.assertRaises(ValueError, msg=f"Must reject {bad_id!r}"):
                reg.register(MockProvider(provider_id=bad_id))


class TestPhase332AdapterHardening(unittest.TestCase):
    def _adapter(self, handler, *, max_response_bytes=2 * 1024 * 1024, health_max_response_bytes=64 * 1024, max_retries=0, max_retry_sleep_seconds=1.0, app_env="development", models="default"):
        m = (
            {"m1": ProviderCapabilities(supports_streaming=True, supports_usage_in_stream=True)}
            if models == "default"
            else models
        )
        return OpenAICompatibleAdapter(
            provider_id="hardened",
            base_url="https://api.example.com/v1",
            models=m,
            app_env=app_env,
            max_retries=max_retries,
            max_retry_sleep_seconds=max_retry_sleep_seconds,
            max_response_bytes=max_response_bytes,
            health_max_response_bytes=health_max_response_bytes,
            transport=httpx.MockTransport(handler),
        )

    def test_upstream_error_never_leaks_pii_prompts_or_keys(self):
        body = {
            "error": {
                "code": "invalid_request_error",
                "message": (
                    "Echoed prompt: my SSN is 123-45-6789, email alice@example.com, "
                    "key gsk_secret1234567890"
                ),
            }
        }
        adapter = self._adapter(lambda _r: httpx.Response(400, json=body))
        with self.assertRaises(ProviderError) as ctx:
            asyncio.run(adapter.generate(_req()))
        asyncio.run(adapter.close())
        msg = str(ctx.exception)
        for leak in ("123-45-6789", "alice@example.com", "Echoed prompt", "gsk_secret1234567890"):
            self.assertNotIn(leak, msg)
        self.assertIn("invalid_request_error", msg)

    def test_premature_sse_eof_marks_stream_failed_and_blocks_fallback(self):
        # Emitted partial content then EOF with neither [DONE] nor finish_reason
        adapter = self._adapter(
            lambda _r: httpx.Response(
                200,
                headers={"content-type": "text/event-stream"},
                stream=_AsyncChunks([b'data: {"choices":[{"delta":{"content":"partial"}}]}\n\n']),
            )
        )

        async def _collect():
            out = [c async for c in adapter.stream(_req(stream=True))]
            await adapter.close()
            return out

        chunks = asyncio.run(_collect())
        self.assertEqual(chunks[0].delta_text, "partial")
        self.assertIsNotNone(chunks[-1].error)
        self.assertEqual(chunks[-1].error.code, ProviderErrorCode.INVALID_RESPONSE)
        # Fallback MUST remain prohibited once content started streaming
        self.assertFalse(can_fallback_after_error(chunks[-1].error, stream_started=True))

        # Empty EOF without [DONE] raises INVALID_RESPONSE directly
        empty_eof = self._adapter(
            lambda _r: httpx.Response(
                200,
                headers={"content-type": "text/event-stream"},
                stream=_AsyncChunks([b": keepalive\n\n"]),
            )
        )
        with self.assertRaises(ProviderError) as err_empty:
            asyncio.run(self._drain(empty_eof))
        self.assertEqual(err_empty.exception.code, ProviderErrorCode.INVALID_RESPONSE)

    @staticmethod
    async def _drain(adapter: OpenAICompatibleAdapter):
        try:
            async for _ in adapter.stream(_req(stream=True)):
                pass
        finally:
            await adapter.close()

    def test_streaming_utf8_byte_limit_enforced(self):
        # 400 rocket emojis = 400 chars, 1600 UTF-8 bytes > 1024 limit
        big_utf8 = ("\U0001f680" * 400).encode("utf-8")
        adapter = self._adapter(
            lambda _r: httpx.Response(
                200,
                headers={"content-type": "text/event-stream"},
                stream=_AsyncChunks([b'data: {"choices":[{"delta":{"content":"' + big_utf8 + b'"}}]}\n\n']),
            ),
            max_response_bytes=1024,
        )
        with self.assertRaises(ProviderError) as err:
            asyncio.run(self._drain(adapter))
        self.assertEqual(err.exception.code, ProviderErrorCode.INVALID_RESPONSE)

    def test_health_check_rejects_oversized_models_response(self):
        adapter = self._adapter(
            lambda _r: httpx.Response(200, content=b"x" * 1024),
            health_max_response_bytes=256,
        )
        health = asyncio.run(adapter.health_check())
        asyncio.run(adapter.close())
        self.assertEqual(health.status, "degraded")

    def test_multiple_tool_call_deltas_preserved(self):
        raw_sse = [
            b'data: {"choices":[{"delta":{"tool_calls":[{"index":0,"id":"a"},{"index":1,"id":"b"}]},"finish_reason":"tool_calls"}]}\n\n',
            b"data: [DONE]\n\n",
        ]
        adapter = self._adapter(
            lambda _r: httpx.Response(
                200,
                headers={"content-type": "text/event-stream"},
                stream=_AsyncChunks(raw_sse),
            )
        )

        async def _collect():
            out = [c async for c in adapter.stream(_req(stream=True))]
            await adapter.close()
            return out

        chunks = asyncio.run(_collect())
        self.assertEqual(len(chunks[0].tool_call_deltas), 2)
        self.assertEqual(chunks[0].tool_call_deltas[1]["id"], "b")
        # Legacy single-delta field preserved
        self.assertEqual(chunks[0].tool_call_delta["id"], "a")

    def test_normalize_usage_handles_booleans_negatives_and_bad_strings(self):
        adapter = self._adapter(lambda _r: httpx.Response(200, json={}))
        for bad_usage in (
            {"prompt_tokens": True, "completion_tokens": "oops"},
            {"prompt_tokens": -5, "completion_tokens": 10},
            {"prompt_tokens": 10, "completion_tokens": False},
            {"prompt_tokens": 1.5, "completion_tokens": 2},
        ):
            u = adapter.normalize_usage(bad_usage, _req(), "hello")
            self.assertTrue(u.estimated, msg=f"Should fall back to estimated for {bad_usage}")
            self.assertGreaterEqual(u.prompt_tokens, 0)
            self.assertGreaterEqual(u.completion_tokens, 0)
        asyncio.run(adapter.close())

    def test_large_retry_after_skips_premature_retry(self):
        calls = {"n": 0}

        def _handler(_r: httpx.Request) -> httpx.Response:
            calls["n"] += 1
            return httpx.Response(429, headers={"Retry-After": "60"}, json={"error": {"message": "slow down"}})

        adapter = self._adapter(_handler, max_retries=2, max_retry_sleep_seconds=1.0)
        with self.assertRaises(ProviderError) as err:
            asyncio.run(adapter.generate(_req()))
        asyncio.run(adapter.close())
        self.assertEqual(calls["n"], 1)
        self.assertEqual(err.exception.code, ProviderErrorCode.RATE_LIMITED)
        self.assertEqual(err.exception.retry_after_seconds, 60.0)

    def test_production_requires_explicit_models_map(self):
        with self.assertRaises(ValueError):
            self._adapter(lambda _r: httpx.Response(200, json={}), app_env="production", models=None)


if __name__ == "__main__":
    unittest.main()
