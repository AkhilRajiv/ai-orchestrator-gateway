"""Phase 3.5 tests: Multi-provider benchmark framework, dataset, evaluator, stats & CLI.

Strictly offline using MockProvider (zero network calls, zero live credentials).
"""

from __future__ import annotations

import asyncio
import json
import tempfile
import unittest
from decimal import Decimal
from pathlib import Path

from app.benchmark import (
    BenchmarkCase,
    BenchmarkRunConfig,
    EvaluationCriteria,
    JsonValidationSpec,
    ProviderTargetConfig,
    build_default_provider_presets,
    build_offline_mock_registry,
    compare_reports,
    compute_percentile,
    evaluate_response,
    load_dataset,
    load_targets_from_json,
    render_json_report,
    render_markdown_report,
    run_benchmark,
    summarize_latencies,
    write_report_files,
)
from app.benchmark.cli import main as cli_main
from app.providers.base import (
    ChatMessage,
    ProviderCapabilities,
    ProviderError,
    ProviderErrorCode,
    UsageMetrics,
)
from app.providers.mock import MockProvider
from app.providers.pricing import ModelPricing, PricingTable
from app.providers.registry import ProviderRegistry


class _SlowProvider(MockProvider):
    """Triggers asyncio.TimeoutError inside benchmark runner."""

    async def generate(self, req):
        await asyncio.sleep(0.2)
        return await super().generate(req)


class TestPhase35DatasetAndPresets(unittest.TestCase):
    def test_default_60_dataset_composition_and_pii_clean(self) -> None:
        cases, meta = load_dataset()
        self.assertEqual(len(cases), 60)
        self.assertEqual(meta["selected_count"], 60)
        self.assertEqual(len(meta["counts_by_category"]), 6)
        for cat, count in meta["counts_by_category"].items():
            self.assertEqual(count, 10, f"Expected 10 cases in category {cat}")
        self.assertEqual(len({c.case_id for c in cases}), 60)
        for diff in ("easy", "medium", "hard"):
            self.assertGreater(meta["counts_by_difficulty"].get(diff, 0), 0)

    def test_dataset_rejects_duplicate_case_ids_and_undeclared_pii(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            dup_file = Path(tmp) / "dup.json"
            dup_file.write_text(
                json.dumps({
                    "name": "dup",
                    "version": "1.0",
                    "cases": [
                        {
                            "case_id": "c1",
                            "category": "general_reasoning",
                            "difficulty": "easy",
                            "messages": [{"role": "user", "content": "1+1?"}],
                            "expected_behavior": "2",
                        },
                        {
                            "case_id": "c1",
                            "category": "general_reasoning",
                            "difficulty": "easy",
                            "messages": [{"role": "user", "content": "2+2?"}],
                            "expected_behavior": "4",
                        },
                    ],
                }),
                encoding="utf-8",
            )
            with self.assertRaises(ValueError):
                load_dataset(dup_file)

            pii_file = Path(tmp) / "pii.json"
            pii_file.write_text(
                json.dumps({
                    "name": "pii",
                    "version": "1.0",
                    "cases": [
                        {
                            "case_id": "p1",
                            "category": "general_reasoning",
                            "difficulty": "easy",
                            "messages": [{"role": "user", "content": "My SSN is 123-45-6789."}],
                            "expected_behavior": "should fail loader",
                        }
                    ],
                }),
                encoding="utf-8",
            )
            with self.assertRaises(ValueError):
                load_dataset(pii_file)

    def test_default_presets_never_assume_zdr_or_invent_pricing(self) -> None:
        presets = build_default_provider_presets()
        self.assertEqual(set(presets.keys()), {"groq", "gemini", "openrouter"})
        for pid, cfg in presets.items():
            self.assertEqual(cfg.adapter_type, "openai_compat")
            self.assertEqual(cfg.capabilities.privacy_tier, "standard_no_train", pid)
            self.assertIsNone(cfg.pricing, f"{pid} must not hardcode speculative pricing")
            self.assertNotIn("gsk_", repr(cfg))
            self.assertIn("secret_env_ref=", repr(cfg))

    def test_cli_refuses_live_mode_without_confirm_flag(self) -> None:
        rc = cli_main(["--mode", "live", "--providers", "groq"])
        self.assertEqual(rc, 2)

    def test_load_custom_targets_json_and_reject_unsafe_env_ref(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ok_path = Path(tmp) / "targets.json"
            ok_path.write_text(
                json.dumps({
                    "targets": [
                        {
                            "provider_id": "custom_compat",
                            "model": "custom-m1",
                            "adapter_type": "openai_compat",
                            "base_url": "https://api.example.com/v1",
                            "secret_env_ref": "OPENROUTER_API_KEY",
                            "capabilities": {"supports_streaming": True, "privacy_tier": "standard_no_train"},
                        }
                    ]
                }),
                encoding="utf-8",
            )
            targets = load_targets_from_json(ok_path)
            self.assertEqual(len(targets), 1)
            self.assertEqual(targets[0].provider_id, "custom_compat")
            self.assertIsNone(targets[0].pricing)

            bad_path = Path(tmp) / "bad.json"
            bad_path.write_text(
                json.dumps({
                    "targets": [
                        {
                            "provider_id": "bad",
                            "model": "m",
                            "secret_env_ref": "DATABASE_URL",
                        }
                    ]
                }),
                encoding="utf-8",
            )
            with self.assertRaises(ValueError):
                load_targets_from_json(bad_path)


class TestPhase35EvaluatorAndStats(unittest.TestCase):
    def test_json_evaluation_strict_types_and_fence_rejection(self) -> None:
        case = BenchmarkCase(
            case_id="j1",
            category="structured_json",
            difficulty="medium",
            response_format_type="json_object",
            messages=(ChatMessage(role="user", content="return json"),),
            expected_behavior="strict json",
            criteria=EvaluationCriteria(
                must_parse_json_only=True,
                forbid_markdown_fences=True,
                json_spec=JsonValidationSpec(
                    required_keys=("code", "ok", "status"),
                    field_types={"code": "int", "ok": "bool", "status": "str"},
                    enum_values={"status": ("allow", "deny")},
                    exact_values={"code": 1},
                ),
            ),
        )
        ok, jv, _ = evaluate_response(case, '{"code": 1, "ok": true, "status": "allow"}')
        self.assertTrue(ok)
        self.assertTrue(jv)

        # bool True must NOT satisfy int 1
        ok_bool, jv_bool, _ = evaluate_response(case, '{"code": true, "ok": true, "status": "allow"}')
        self.assertFalse(ok_bool)
        self.assertTrue(jv_bool)

        # Markdown fence rejected when must_parse_json_only + forbid_markdown_fences
        ok_fence, jv_fence, _ = evaluate_response(
            case, '```json\n{"code": 1, "ok": true, "status": "allow"}\n```'
        )
        self.assertFalse(ok_fence)
        self.assertFalse(jv_fence)

        # Non-JSON case reports json_valid=None (not False!)
        text_case = BenchmarkCase(
            case_id="t1",
            category="general_reasoning",
            difficulty="easy",
            messages=(ChatMessage(role="user", content="2+2"),),
            expected_behavior="4",
            criteria=EvaluationCriteria(must_contain_all=("4",)),
        )
        ok_t, jv_t, _ = evaluate_response(text_case, "The answer is 4.")
        self.assertTrue(ok_t)
        self.assertIsNone(jv_t)

    def test_python_and_instruction_checks(self) -> None:
        code_case = BenchmarkCase(
            case_id="py1",
            category="coding_debugging",
            difficulty="easy",
            messages=(ChatMessage(role="user", content="write fn"),),
            expected_behavior="valid python",
            criteria=EvaluationCriteria(must_be_valid_python=True, must_contain_all=("def f",)),
        )
        self.assertTrue(evaluate_response(code_case, "```python\ndef f(x):\n    return x\n```")[0])
        self.assertFalse(evaluate_response(code_case, "def f(x) return x")[0])

        inst_case = BenchmarkCase(
            case_id="in1",
            category="instruction_following",
            difficulty="medium",
            messages=(ChatMessage(role="user", content="2 lines"),),
            expected_behavior="2 lines",
            criteria=EvaluationCriteria(exact_line_count=2, must_not_contain=("forbidden",)),
        )
        self.assertTrue(evaluate_response(inst_case, "first line\nsecond line")[0])
        self.assertFalse(evaluate_response(inst_case, "first line\nforbidden line")[0])
        self.assertFalse(evaluate_response(inst_case, "only one line")[0])

    def test_percentiles_and_missing_values_never_become_zero(self) -> None:
        self.assertIsNone(compute_percentile([], 95))
        self.assertEqual(compute_percentile([42.0], 50), 42.0)
        self.assertEqual(compute_percentile([10.0, 20.0, 30.0, 40.0], 50), 25.0)
        self.assertEqual(compute_percentile([10.0, 20.0, 30.0, 40.0], 95), 38.5)

        empty_stats = summarize_latencies([])
        self.assertEqual(empty_stats.count, 0)
        self.assertIsNone(empty_stats.mean_ms)
        self.assertIsNone(empty_stats.median_ms)
        self.assertIsNone(empty_stats.p95_ms)

        single_stats = summarize_latencies([12.5])
        self.assertEqual(single_stats.mean_ms, 12.5)
        self.assertEqual(single_stats.median_ms, 12.5)
        self.assertIsNone(single_stats.p95_ms)


class TestPhase35RunnerReportsAndSafety(unittest.IsolatedAsyncioTestCase):
    async def test_offline_run_reproducible_with_full_60_cases(self) -> None:
        cases, ds_meta = load_dataset()
        cfg = BenchmarkRunConfig(mode="offline", stream=True, concurrency=2, max_requests_per_provider=60)

        reg1, targets1, pt1 = build_offline_mock_registry(cases)
        rep1 = await run_benchmark(reg1, targets1, cases, cfg, pricing_table=pt1, dataset_metadata=ds_meta)
        await reg1.close_all()

        reg2, targets2, pt2 = build_offline_mock_registry(cases)
        rep2 = await run_benchmark(reg2, targets2, cases, cfg, pricing_table=pt2, dataset_metadata=ds_meta)
        await reg2.close_all()

        self.assertEqual(len(rep1.summaries), 3)
        self.assertFalse(rep1.recommendations["evidence_sufficient"])
        self.assertIsNone(rep1.recommendations["overall_winner"])
        self.assertFalse(rep1.recommendations["production_routing_modified"])

        s1_fast, s1_ns, s1_flaky = rep1.summaries
        s2_fast, s2_ns, s2_flaky = rep2.summaries

        # Reproducible quality/count outcomes across runs
        self.assertEqual(s1_fast.successful_requests, 60)
        self.assertEqual(s1_fast.quality.correctness_rate, s2_fast.quality.correctness_rate)
        self.assertEqual(s1_fast.quality.correctness_rate, 1.0)
        self.assertEqual(s1_fast.quality.json_validity_rate, 1.0)
        self.assertIsNotNone(s1_fast.ttft.median_ms)
        self.assertEqual(s1_fast.tokens.reported_usage_count, 60)
        self.assertEqual(s1_fast.cost.priced_request_count, 60)
        self.assertIsNotNone(s1_fast.cost.total_estimated_cost_usd)

        # Non-stream unpriced preserves None for TTFT, tokens, and cost
        self.assertIsNone(s1_ns.ttft.median_ms)
        self.assertEqual(s1_ns.tokens.missing_usage_count, 60)
        self.assertIsNone(s1_ns.tokens.total_prompt_tokens)
        self.assertIsNone(s1_ns.cost.total_estimated_cost_usd)
        self.assertEqual(s1_ns.cost.unpriced_request_count, 60)
        self.assertEqual(s1_ns.successful_requests, s2_ns.successful_requests)

        # Flaky provider records TIMEOUT, RATE_LIMITED, and malformed JSON accurately
        self.assertGreater(s1_flaky.timeout_count, 0)
        self.assertGreater(s1_flaky.rate_limit_count, 0)
        self.assertEqual(s1_flaky.failed_requests, s2_flaky.failed_requests)
        self.assertLess(s1_flaky.quality.json_validity_rate, 1.0)

        # Report generation & multi-run comparison
        with tempfile.TemporaryDirectory() as tmp:
            jpath, mpath = write_report_files(rep1, tmp, prefix="run1")
            self.assertTrue(jpath.exists())
            self.assertTrue(mpath.exists())
            md_text = mpath.read_text(encoding="utf-8")
            self.assertIn("N/A", md_text)
            self.assertIn("No Automatic Winner", md_text)

            cmp_out = compare_reports(json.loads(render_json_report(rep1)), json.loads(render_json_report(rep2)))
            self.assertEqual(len(cmp_out["comparisons"]), 3)
            for item in cmp_out["comparisons"]:
                self.assertEqual(item["success_rate_delta"], 0.0)
                self.assertEqual(item["correctness_rate_delta"], 0.0)

    async def test_live_mode_disabled_by_default_and_cli_refuses(self) -> None:
        cases, _ = load_dataset(limit=2)
        reg = ProviderRegistry()
        cfg = BenchmarkRunConfig(mode="live")
        with self.assertRaises(PermissionError):
            await run_benchmark(reg, [], cases, cfg, live_confirmed=False)

    async def test_timeout_pii_policy_and_secret_redaction_in_reports(self) -> None:
        cases = [
            BenchmarkCase(
                case_id="c_ok",
                category="general_reasoning",
                difficulty="easy",
                messages=(ChatMessage(role="user", content="normal question"),),
                expected_behavior="ok",
            ),
            BenchmarkCase(
                case_id="c_pii",
                category="general_reasoning",
                difficulty="easy",
                contains_pii=True,
                messages=(ChatMessage(role="user", content="sensitive test placeholder"),),
                expected_behavior="skipped on ordinary cloud",
            ),
        ]

        # 1. Secret leaked in ProviderError must be redacted in results & reports
        secret_tok = "gsk_" + "FAKEBENCHSECRET9876543210abcdef"
        reg_sec = ProviderRegistry()
        p_sec = MockProvider(
            provider_id="sec_mock",
            always_fail=ProviderError(
                ProviderErrorCode.AUTH_ERROR,
                f"Rejected Authorization: Bearer {secret_tok}",
                provider_id="sec_mock",
                http_status=401,
            ),
            models={"m1": ProviderCapabilities(privacy_tier="standard_no_train")},
        )
        reg_sec.register(p_sec)
        target_sec = ProviderTargetConfig(
            provider_id="sec_mock",
            model="m1",
            adapter_type="mock",
            capabilities=p_sec.get_capabilities("m1"),
        )
        rep_sec = await run_benchmark(
            reg_sec,
            [target_sec],
            cases,
            BenchmarkRunConfig(mode="offline", stream=False, allow_pii_prompts=True),
        )
        self.assertEqual(rep_sec.results[0].status, "error")
        self.assertEqual(rep_sec.results[1].status, "skipped")
        self.assertEqual(rep_sec.results[1].skipped_reason, "pii_blocked_by_policy")
        self.assertNotIn(secret_tok, render_json_report(rep_sec))
        self.assertNotIn(secret_tok, render_markdown_report(rep_sec))

        # 2. Asyncio timeout handled deterministically
        reg_to = ProviderRegistry()
        p_slow = _SlowProvider(
            provider_id="slow_mock",
            default_response="late",
            models={"m1": ProviderCapabilities(supports_streaming=False, privacy_tier="local_private")},
        )
        reg_to.register(p_slow)
        target_to = ProviderTargetConfig(
            provider_id="slow_mock",
            model="m1",
            adapter_type="mock",
            capabilities=p_slow.get_capabilities("m1"),
        )
        rep_to = await run_benchmark(
            reg_to,
            [target_to],
            cases[:1],
            BenchmarkRunConfig(mode="offline", stream=False, timeout_seconds=0.05),
        )
        self.assertEqual(rep_to.summaries[0].timeout_count, 1)
        self.assertEqual(rep_to.results[0].error_code, ProviderErrorCode.TIMEOUT.value)


if __name__ == "__main__":
    unittest.main()
