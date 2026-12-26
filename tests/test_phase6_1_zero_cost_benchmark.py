"""Phase 6.1 tests: Zero-cost benchmark readiness, safety guards, local path & reporting.

Strictly offline: zero live API calls, zero secret reads, zero package installs.
"""

from __future__ import annotations

import io
import json
import os
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

import numpy as np

from app.benchmark import (
    BenchmarkCase,
    BenchmarkRunConfig,
    EvaluationCriteria,
    JsonValidationSpec,
    ProviderTargetConfig,
    build_default_provider_presets,
    build_local_qwen_registry,
    build_local_qwen_target,
    build_offline_mock_registry,
    compare_reports,
    evaluate_response,
    load_dataset,
    load_targets_from_json,
    render_json_report,
    render_markdown_report,
    run_benchmark,
    try_load_local_qwen_engine,
)
from app.benchmark import cli as bench_cli
from app.providers.base import ChatMessage, ProviderCapabilities
from app.providers.mock import MockProvider
from app.providers.openai_compat import OpenAICompatibleAdapter
from app.providers.registry import ProviderRegistry


class _StubLocalEngine:
    """Minimal in-memory stand-in for LocalInferenceEngine (zero ML imports)."""

    def __init__(self, reply: str = "4") -> None:
        self.model_id = "Qwen/Qwen2.5-1.5B-Instruct"
        self.device = "cpu"
        self._reply = reply
        self.calls: list[tuple[str, str]] = []

    def generate_with_status(self, context: str, prompt: str, conversation_history=None):
        self.calls.append((context, prompt))
        return self._reply, np.array([-0.1], dtype=np.float32), False


class TestPhase61ZeroCostDefaultsAndPresets(unittest.TestCase):
    def test_zero_cost_benchmark_run_config_defaults_and_live_retry_guard(self) -> None:
        cfg = BenchmarkRunConfig()
        self.assertEqual(cfg.mode, "offline")
        self.assertEqual(cfg.max_retries, 0)
        self.assertFalse(cfg.allow_external_fallback)
        self.assertFalse(cfg.allow_pii_prompts)
        self.assertTrue(cfg.zero_cost_policy)

        # Live mode strictly forbids retries > 0
        with self.assertRaises(ValueError):
            BenchmarkRunConfig(mode="live", max_retries=1)
        with self.assertRaises(ValueError):
            BenchmarkRunConfig(mode="live", max_retries=2)

        # Offline & local modes strictly forbid external fallback
        with self.assertRaises(ValueError):
            BenchmarkRunConfig(mode="offline", allow_external_fallback=True)
        with self.assertRaises(ValueError):
            BenchmarkRunConfig(mode="local", allow_external_fallback=True)

    def test_all_cloud_presets_disabled_and_document_free_tier_restrictions(self) -> None:
        presets = build_default_provider_presets()
        self.assertEqual(set(presets.keys()), {"groq", "gemini", "openrouter"})
        for pid, cfg in presets.items():
            self.assertFalse(cfg.live_benchmark_enabled, pid)
            self.assertFalse(cfg.zero_cost_verified, pid)
            self.assertFalse(cfg.allow_cloud_fallback, pid)
            self.assertIsNone(cfg.pricing, pid)
            self.assertEqual(cfg.capabilities.privacy_tier, "standard_no_train", pid)
            self.assertTrue(cfg.free_tier_notes, f"{pid} must document free-tier restrictions")

        self.assertIn("settings/limits", presets["groq"].free_tier_notes)
        self.assertIn("improve Google products", presets["gemini"].free_tier_notes)
        self.assertIn("50 RPD", presets["openrouter"].free_tier_notes)

    def test_custom_target_loader_defaults_safe_and_validates_adapter_type(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "targets.json"
            p.write_text(
                json.dumps({
                    "targets": [
                        {
                            "provider_id": "custom_cloud",
                            "model": "m1",
                            "base_url": "https://api.example.com/v1",
                            "secret_env_ref": "OPENROUTER_API_KEY",
                        }
                    ]
                }),
                encoding="utf-8",
            )
            loaded = load_targets_from_json(p)
            self.assertFalse(loaded[0].live_benchmark_enabled)
            self.assertFalse(loaded[0].zero_cost_verified)
            self.assertFalse(loaded[0].allow_cloud_fallback)

            bad = Path(tmp) / "bad_adapter.json"
            bad.write_text(
                json.dumps({
                    "targets": [
                        {
                            "provider_id": "bad",
                            "model": "m1",
                            "adapter_type": "arbitrary_remote",
                        }
                    ]
                }),
                encoding="utf-8",
            )
            with self.assertRaises(ValueError):
                load_targets_from_json(bad)

    def test_local_qwen_optional_and_no_ml_import_when_disabled(self) -> None:
        target = build_local_qwen_target()
        self.assertEqual(target.provider_id, "local_qwen")
        self.assertEqual(target.adapter_type, "local_inprocess")
        self.assertEqual(target.capabilities.privacy_tier, "local_private")
        self.assertIsNone(target.secret_env_ref)
        self.assertFalse(target.live_benchmark_enabled)
        self.assertTrue(target.zero_cost_verified)
        self.assertFalse(target.allow_cloud_fallback)

        had_local_ml = "app.local_ml" in sys.modules
        with self.assertRaises(RuntimeError) as ctx:
            try_load_local_qwen_engine(local_inference_enabled=False)
        self.assertIn("no cloud fallback", str(ctx.exception).lower())
        if not had_local_ml:
            self.assertNotIn("app.local_ml", sys.modules)


class TestPhase61DeterministicQualityChecks(unittest.TestCase):
    def test_strict_json_rejects_nan_infinity_and_extra_keys(self) -> None:
        case = BenchmarkCase(
            case_id="strict_json_01",
            category="structured_json",
            difficulty="medium",
            response_format_type="json_object",
            messages=(ChatMessage(role="user", content="return json"),),
            expected_behavior="strict RFC 8259 json without extra keys",
            criteria=EvaluationCriteria(
                must_parse_json_only=True,
                json_spec=JsonValidationSpec(
                    required_keys=("score", "status"),
                    field_types={"score": "float", "status": "str"},
                    no_extra_keys=True,
                ),
            ),
        )
        ok, jv, _ = evaluate_response(case, '{"score": 0.9, "status": "ok"}')
        self.assertTrue(ok)
        self.assertTrue(jv)

        ok_nan, jv_nan, _ = evaluate_response(case, '{"score": NaN, "status": "ok"}')
        self.assertFalse(ok_nan)
        self.assertFalse(jv_nan)

        ok_inf, jv_inf, _ = evaluate_response(case, '{"score": Infinity, "status": "ok"}')
        self.assertFalse(ok_inf)
        self.assertFalse(jv_inf)

        ok_extra, jv_extra, checks = evaluate_response(
            case, '{"score": 0.9, "status": "ok", "extra": 123}'
        )
        self.assertFalse(ok_extra)
        self.assertTrue(jv_extra)
        self.assertTrue(any(c.name == "json_no_extra_keys" and not c.passed for c in checks))

    def test_required_python_defs_and_invalid_regex_safety(self) -> None:
        py_case = BenchmarkCase(
            case_id="py_ast_01",
            category="coding_debugging",
            difficulty="easy",
            messages=(ChatMessage(role="user", content="define add_numbers"),),
            expected_behavior="real function def",
            criteria=EvaluationCriteria(
                must_be_valid_python=True,
                required_python_defs=("add_numbers",),
            ),
        )
        self.assertTrue(
            evaluate_response(py_case, "def add_numbers(a, b):\n    return a + b\n")[0]
        )
        # Comment spoofing must fail AST def check
        ok_comment, _, checks = evaluate_response(py_case, "# def add_numbers\nx = 1\n")
        self.assertFalse(ok_comment)
        self.assertTrue(any(c.name == "python_required_defs" and not c.passed for c in checks))

        bad_regex_case = BenchmarkCase(
            case_id="re_bad_01",
            category="instruction_following",
            difficulty="easy",
            messages=(ChatMessage(role="user", content="hi"),),
            expected_behavior="safe regex failure",
            criteria=EvaluationCriteria(regex_patterns=("[unclosed",)),
        )
        ok_re, _, re_checks = evaluate_response(bad_regex_case, "hi")
        self.assertFalse(ok_re)
        self.assertTrue(any(c.detail == "invalid regex pattern" for c in re_checks))


class TestPhase61CLISafetyAndOfflineIsolation(unittest.TestCase):
    def test_offline_cli_runs_without_credentials_or_network(self) -> None:
        clean_env = {
            k: v
            for k, v in os.environ.items()
            if not k.endswith("_API_KEY")
        }
        buf_out = io.StringIO()
        buf_err = io.StringIO()
        with (
            patch.dict(os.environ, clean_env, clear=True),
            patch("app.benchmark.cli.resolve_secret_from_env", side_effect=AssertionError("must not read secrets")),
            patch("httpx.AsyncClient", side_effect=AssertionError("must not open HTTP client")),
            redirect_stdout(buf_out),
            redirect_stderr(buf_err),
        ):
            rc = bench_cli.main(["--mode", "offline", "--limit", "6"])
        self.assertEqual(rc, 0)
        md = buf_out.getvalue()
        self.assertIn("MOCK FIXTURE RESULTS — NOT REAL MODEL PERFORMANCE", md)
        self.assertIn("`mock_fixture`", md)
        self.assertIn("Mock only:** `True`", md)
        self.assertIn("Real model comparison allowed:** `False`", md)

    def test_live_cli_blocks_all_default_cloud_presets_even_with_confirm_flag(self) -> None:
        buf_out = io.StringIO()
        buf_err = io.StringIO()
        with (
            patch("app.benchmark.cli.resolve_secret_from_env", side_effect=AssertionError("disabled presets must not resolve keys")),
            patch("httpx.AsyncClient", side_effect=AssertionError("must not make live calls")),
            redirect_stdout(buf_out),
            redirect_stderr(buf_err),
        ):
            rc = bench_cli.main(
                ["--mode", "live", "--confirm-live", "--providers", "groq,gemini,openrouter", "--limit", "1"]
            )
        self.assertEqual(rc, 2)
        err = buf_err.getvalue()
        self.assertIn("BLOCKED: Provider 'groq'", err)
        self.assertIn("BLOCKED: Provider 'gemini'", err)
        self.assertIn("BLOCKED: Provider 'openrouter'", err)
        self.assertIn("zero-cost policy", err)

    def test_live_registry_warns_for_unverified_placeholder_and_missing_secret(self) -> None:
        cfg = BenchmarkRunConfig(mode="live", zero_cost_policy=True)
        fake_secret = "sk-" + "FAKEKEYTEST1234567890"
        targets = [
            ProviderTargetConfig(
                provider_id="unverified_cloud",
                model="m1",
                adapter_type="openai_compat",
                base_url="https://api.example.com/v1",
                secret_env_ref="OPENROUTER_API_KEY",
                live_benchmark_enabled=True,
                zero_cost_verified=False,
            ),
            ProviderTargetConfig(
                provider_id="placeholder_cloud",
                model="SET_ACTIVE_MODEL",
                adapter_type="openai_compat",
                base_url="https://api.example.com/v1",
                secret_env_ref="GEMINI_API_KEY",
                live_benchmark_enabled=True,
                zero_cost_verified=True,
            ),
            ProviderTargetConfig(
                provider_id="missing_key_cloud",
                model="m1",
                adapter_type="openai_compat",
                base_url="https://api.example.com/v1",
                secret_env_ref="OPENROUTER_API_KEY",
                live_benchmark_enabled=True,
                zero_cost_verified=True,
            ),
        ]
        with patch("app.benchmark.cli.resolve_secret_from_env", return_value=""):
            reg, ready, _pricing, warnings = bench_cli._build_live_registry(targets, cfg)
        self.assertEqual(ready, [])
        self.assertEqual(reg.list_provider_ids(), [])
        self.assertEqual(len(warnings), 3)
        joined = "\n".join(warnings)
        self.assertIn("not verified as zero-cost", joined)
        self.assertIn("placeholder", joined)
        self.assertIn("unset or empty", joined)
        self.assertNotIn(fake_secret, joined)

    def test_local_cli_disabled_by_default_without_cloud_fallback(self) -> None:
        buf_err = io.StringIO()
        with (
            patch.object(bench_cli.settings, "LOCAL_INFERENCE_ENABLED", False),
            patch("httpx.AsyncClient", side_effect=AssertionError("must not fall back to cloud")),
            redirect_stderr(buf_err),
        ):
            rc = bench_cli.main(["--mode", "local", "--limit", "1"])
        self.assertEqual(rc, 2)
        self.assertIn("no cloud fallback", buf_err.getvalue().lower())


class TestPhase61RunnerIsolationAndReporting(unittest.IsolatedAsyncioTestCase):
    async def test_offline_mode_blocks_openai_compat_target_and_adapter(self) -> None:
        cases, _ = load_dataset(limit=1)
        reg = ProviderRegistry()
        cloud_target = ProviderTargetConfig(
            provider_id="groq",
            model="llama-3.1-8b-instant",
            adapter_type="openai_compat",
            base_url="https://api.groq.com/openai/v1",
            secret_env_ref="GROQ_API_KEY",
        )
        with self.assertRaises(PermissionError):
            await run_benchmark(reg, [cloud_target], cases, BenchmarkRunConfig(mode="offline"))

        # Even if labeled adapter_type="mock", an OpenAICompatibleAdapter instance is blocked.
        adapter = OpenAICompatibleAdapter(
            provider_id="sneaky",
            base_url="https://api.example.com/v1",
            api_key="gsk_" + "FAKETESTKEY0000000000",
            models={"m1": ProviderCapabilities()},
        )
        reg.register(adapter)
        sneaky_target = ProviderTargetConfig(
            provider_id="sneaky",
            model="m1",
            adapter_type="mock",
        )
        try:
            with self.assertRaises(PermissionError):
                await run_benchmark(reg, [sneaky_target], cases, BenchmarkRunConfig(mode="offline"))
        finally:
            await reg.close_all()

    async def test_live_mode_skips_disabled_cloud_target_with_warning(self) -> None:
        cases, _ = load_dataset(limit=2)
        reg = ProviderRegistry()
        mock = MockProvider(
            provider_id="groq",
            default_response="should never run",
            models={"m1": ProviderCapabilities()},
        )
        reg.register(mock)
        disabled_target = ProviderTargetConfig(
            provider_id="groq",
            model="m1",
            adapter_type="openai_compat",
            live_benchmark_enabled=False,
            zero_cost_verified=False,
        )
        report = await run_benchmark(
            reg,
            [disabled_target],
            cases,
            BenchmarkRunConfig(mode="live"),
            live_confirmed=True,
        )
        self.assertEqual(len(mock.calls), 0)
        self.assertEqual(report.summaries[0].skipped_requests, 2)
        self.assertEqual(report.results[0].skipped_reason, "live_benchmark_disabled_zero_cost")
        self.assertTrue(any("BLOCKED:" in w for w in report.warnings))
        self.assertIn("## Warnings", render_markdown_report(report))

    async def test_local_mode_runs_stub_engine_and_distinguishes_from_mock(self) -> None:
        case = BenchmarkCase(
            case_id="loc_01",
            category="general_reasoning",
            difficulty="easy",
            messages=(ChatMessage(role="user", content="What is 2+2?"),),
            expected_behavior="Returns 4.",
            criteria=EvaluationCriteria(must_contain_all=("4",)),
        )
        stub = _StubLocalEngine(reply="4")
        local_reg, local_targets, local_pt = build_local_qwen_registry(stub)
        local_rep = await run_benchmark(
            local_reg,
            local_targets,
            [case],
            BenchmarkRunConfig(mode="local", stream=False),
            pricing_table=local_pt,
        )
        await local_reg.close_all()

        self.assertEqual(len(stub.calls), 1)
        self.assertFalse(local_rep.contains_mock_results)
        self.assertFalse(local_rep.mock_only)
        self.assertEqual(local_rep.summaries[0].result_kind, "local_model")
        self.assertFalse(local_rep.summaries[0].is_mock)
        self.assertEqual(local_rep.summaries[0].quality.correctness_rate, 1.0)
        self.assertEqual(local_rep.recommendations["ranking_basis"], "local_model")
        self.assertFalse(local_rep.recommendations["real_model_comparison_allowed"])
        self.assertNotIn("MOCK FIXTURE RESULTS", render_markdown_report(local_rep))

        # Unavailable local engine skips cleanly without cloud fallback
        empty_reg = ProviderRegistry()
        unavail_rep = await run_benchmark(
            empty_reg,
            [build_local_qwen_target()],
            [case],
            BenchmarkRunConfig(mode="local", stream=False),
        )
        self.assertEqual(unavail_rep.summaries[0].skipped_requests, 1)
        self.assertEqual(unavail_rep.results[0].skipped_reason, "local_engine_unavailable")
        self.assertTrue(any("without cloud fallback" in w for w in unavail_rep.warnings))

        # Comparing mock vs local warns explicitly
        mock_reg, mock_targets, mock_pt = build_offline_mock_registry([case])
        mock_rep = await run_benchmark(
            mock_reg,
            mock_targets,
            [case],
            BenchmarkRunConfig(mode="offline", stream=False),
            pricing_table=mock_pt,
        )
        await mock_reg.close_all()
        self.assertTrue(mock_rep.mock_only)
        self.assertTrue(mock_rep.contains_mock_results)
        self.assertEqual(mock_rep.recommendations["ranking_basis"], "mock_fixture_pipeline_check")
        self.assertEqual(mock_rep.summaries[0].result_kind, "mock_fixture")
        self.assertTrue(mock_rep.summaries[0].is_mock)

        mixed_cmp = compare_reports(
            json.loads(render_json_report(mock_rep)),
            json.loads(render_json_report(local_rep)),
        )
        self.assertTrue(mixed_cmp["baseline_contains_mock"])
        self.assertFalse(mixed_cmp["candidate_contains_mock"])
        self.assertTrue(any("mixes mock fixture" in w for w in mixed_cmp["warnings"]))

        mock_vs_mock = compare_reports(
            json.loads(render_json_report(mock_rep)),
            json.loads(render_json_report(mock_rep)),
        )
        self.assertTrue(mock_vs_mock["baseline_contains_mock"])
        self.assertTrue(mock_vs_mock["candidate_contains_mock"])
        self.assertTrue(any("pipeline determinism only" in w for w in mock_vs_mock["warnings"]))


if __name__ == "__main__":
    unittest.main()
