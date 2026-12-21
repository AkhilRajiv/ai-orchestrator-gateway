import asyncio
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from app import metrics, observability


class _FakeRedis:
    def __init__(self, breaker_state: str = "CLOSED", dlq_len: int = 2):
        self.breaker_state = breaker_state
        self.dlq_len = dlq_len

    async def ping(self):
        return True

    async def llen(self, _key: str):
        return self.dlq_len

    async def get(self, key: str):
        if key == "circuit_breaker:groq:state":
            return self.breaker_state
        return None


class _FakeVectorCache:
    def __init__(self):
        self.client = SimpleNamespace(get_collections=lambda: SimpleNamespace(collections=[]))


class TestPhase6GroqStatusAndMetrics(unittest.TestCase):
    def setUp(self):
        metrics.reset_groq_runtime_status()
        self._orig_deps = dict(observability._deps)
        observability.configure_observability_dependencies(
            redis_client=_FakeRedis(breaker_state="CLOSED", dlq_len=2),
            vector_cache=_FakeVectorCache(),
            local_llm=SimpleNamespace(device="cuda", model_id="Qwen/Qwen2.5-1.5B-Instruct"),
            model_router=SimpleNamespace(groq_client=object()),
            gpu_semaphore=SimpleNamespace(locked=lambda: False),
        )

    def tearDown(self):
        metrics.reset_groq_runtime_status()
        observability._deps.clear()
        observability._deps.update(self._orig_deps)

    def _run_health(self):
        async def _fake_prom():
            return {"status": "connected", "url": "http://localhost:9090"}

        with patch.object(observability, "_check_prometheus_server", _fake_prom):
            return asyncio.run(observability._build_health_report())

    def test_key_present_without_live_call_reports_configured_unverified(self):
        report = self._run_health()
        groq = report["dependencies"]["groq_cloud"]
        self.assertTrue(groq["configured"])
        self.assertEqual(groq["status"], "configured_unverified")
        self.assertEqual(groq["model_status"], "unverified")
        self.assertEqual(groq["circuit_breaker_state"], "CLOSED")
        # Core services are connected and model hasn't failed yet
        self.assertEqual(report["status"], "healthy")

    def test_model_unavailable_marks_degraded_even_when_breaker_closed(self):
        metrics.record_groq_runtime_status(
            "unavailable",
            "Configured model returned 404 model_not_found.",
        )
        report = self._run_health()
        groq = report["dependencies"]["groq_cloud"]
        self.assertEqual(groq["status"], "model_unavailable")
        self.assertEqual(groq["model_status"], "unavailable")
        self.assertEqual(groq["circuit_breaker_state"], "CLOSED")
        self.assertEqual(report["status"], "degraded")

    def test_runtime_error_marks_degraded(self):
        metrics.record_groq_runtime_status("error", "Groq request timed out.")
        report = self._run_health()
        groq = report["dependencies"]["groq_cloud"]
        self.assertEqual(groq["status"], "error")
        self.assertEqual(groq["model_status"], "error")
        self.assertEqual(report["status"], "degraded")

    def test_runtime_available_marks_operational(self):
        metrics.record_groq_runtime_status(
            "available",
            "Last Groq completion succeeded.",
        )
        report = self._run_health()
        groq = report["dependencies"]["groq_cloud"]
        self.assertEqual(groq["status"], "operational")
        self.assertEqual(groq["model_status"], "available")
        self.assertEqual(report["status"], "healthy")

    def test_unconfigured_groq_reports_unconfigured(self):
        observability._deps["model_router"] = SimpleNamespace(groq_client=None)
        report = self._run_health()
        groq = report["dependencies"]["groq_cloud"]
        self.assertFalse(groq["configured"])
        self.assertEqual(groq["status"], "unconfigured")
        self.assertEqual(groq["model_status"], "unconfigured")
        self.assertEqual(report["status"], "healthy")

    def test_bypassed_followup_exposed_in_metrics_snapshot(self):
        before = metrics.read_prometheus_metrics()["cache"]["bypassed_followup"]
        metrics.CACHE_EVENTS_COUNTER.labels(result="bypassed_followup").inc()
        after = metrics.read_prometheus_metrics()["cache"]["bypassed_followup"]
        self.assertEqual(after, before + 1)


if __name__ == "__main__":
    unittest.main()
