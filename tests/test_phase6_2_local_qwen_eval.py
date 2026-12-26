"""Phase 6.2 tests: Local Qwen raw-text/JSON modes, parameter forwarding & offline safety.

Zero GPU, zero model loads, zero network calls, zero ML package imports required.
"""

from __future__ import annotations

import os
import sys
import threading
import types
import unittest
from unittest.mock import patch

import numpy as np

from app.benchmark import (
    BenchmarkCase,
    BenchmarkRunConfig,
    EvaluationCriteria,
    build_local_qwen_registry,
    load_dataset,
    render_markdown_report,
    run_benchmark,
    try_load_local_qwen_engine,
)
from app.local_ml import LocalInferenceEngine
from app.providers.base import ChatMessage, InferenceRequest, ResponseFormatSpec
from app.providers.local_engine import LocalEngineProvider


class _FakeTensor:
    def __init__(self, shape: tuple[int, ...], values: list[int] | None = None) -> None:
        self.shape = shape
        self._values = values or [1] * (shape[-1] if shape else 1)

    def to(self, _device: str) -> "_FakeTensor":
        return self

    def numel(self) -> int:
        return len(self._values)

    def __getitem__(self, item):
        if isinstance(item, tuple) and len(item) == 2:
            _row, slc = item
            if isinstance(slc, slice):
                return _FakeTensor((len(self._values[slc]),), self._values[slc])
        return _FakeTensor((1,), [self._values[item]])

    def item(self) -> int:
        return self._values[0]


class _FakeInputs(dict):
    def __init__(self, input_len: int) -> None:
        ids = _FakeTensor((1, input_len), list(range(10, 10 + input_len)))
        super().__init__(input_ids=ids)
        self.input_ids = ids

    def to(self, _device: str) -> "_FakeInputs":
        return self


class _NoOpCtx:
    def __enter__(self):
        return self

    def __exit__(self, *_args):
        return False


class _FakeOutputs:
    def __init__(self, total_tokens: list[int]) -> None:
        self.sequences = _FakeTensor((1, len(total_tokens)), total_tokens)
        self.scores = ()


class _FakeTokenizer:
    eos_token_id = 999

    def __init__(self) -> None:
        self.last_messages = None

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True):
        self.last_messages = messages
        return "formatted"

    def __call__(self, _texts, return_tensors="pt", truncation=True, max_length=2048):
        return _FakeInputs(input_len=7)

    def decode(self, _tokens, skip_special_tokens=True):
        return "decoded-reply"


class _FakeModel:
    def __init__(self) -> None:
        self.last_kwargs = None
        self.fail_exc: Exception | None = None

    def generate(self, **kwargs):
        self.last_kwargs = dict(kwargs)
        if self.fail_exc is not None:
            raise self.fail_exc
        # 7 prompt tokens + 4 completion tokens ending in EOS
        return _FakeOutputs([1, 2, 3, 4, 5, 6, 7, 101, 102, 103, 999])


def _make_fake_engine() -> tuple[LocalInferenceEngine, _FakeTokenizer, _FakeModel]:
    eng = object.__new__(LocalInferenceEngine)
    eng.model_id = "Qwen/Qwen2.5-1.5B-Instruct"
    eng.device = "cpu"
    eng.dtype = "bfloat16"
    eng.local_files_only = True
    eng._generation_lock = threading.Lock()
    eng.last_generation_truncated = False
    eng.last_usage = None
    eng.max_context_tokens = 4096
    tok = _FakeTokenizer()
    mdl = _FakeModel()
    eng.tokenizer = tok
    eng.model = mdl
    return eng, tok, mdl


def _make_fake_torch() -> types.SimpleNamespace:
    class _FakeOOM(RuntimeError):
        pass

    return types.SimpleNamespace(
        inference_mode=lambda: _NoOpCtx(),
        cuda=types.SimpleNamespace(
            OutOfMemoryError=_FakeOOM,
            is_available=lambda: False,
            empty_cache=lambda: None,
        ),
    )


class TestPhase62LocalInferenceModes(unittest.TestCase):
    def test_build_messages_legacy_json_vs_raw_text(self) -> None:
        eng, _tok, _mdl = _make_fake_engine()
        history = [
            {"role": "user", "content": "Remember codename Orion."},
            {"role": "assistant", "content": "Noted Orion."},
        ]

        # Default (json_mode=True) preserves legacy AIStructuredOutput envelope
        legacy_msgs = eng.build_messages("Trusted system.", "What codename?", history)
        self.assertEqual(legacy_msgs[0]["role"], "system")
        self.assertIn("Trusted system.", legacy_msgs[0]["content"])
        self.assertIn("intent_category", legacy_msgs[0]["content"])
        self.assertIn("confidence_score", legacy_msgs[0]["content"])
        self.assertEqual(legacy_msgs[1:], history + [{"role": "user", "content": "What codename?"}])

        # Raw text mode (json_mode=False) omits JSON envelope completely
        raw_msgs = eng.build_messages("", "Reply READY.", history, json_mode=False)
        self.assertEqual(len(raw_msgs), 3)  # No blank system message injected
        self.assertEqual(raw_msgs[-1], {"role": "user", "content": "Reply READY."})
        for m in raw_msgs:
            self.assertNotIn("intent_category", m["content"])

        raw_with_sys = eng.build_messages("Be concise.", "Hi", None, json_mode=False)
        self.assertEqual(raw_with_sys[0], {"role": "system", "content": "Be concise."})
        self.assertEqual(raw_with_sys[1], {"role": "user", "content": "Hi"})

    def test_generate_with_status_greedy_temp_zero_and_exact_usage(self) -> None:
        eng, tok, mdl = _make_fake_engine()
        fake_torch = _make_fake_torch()
        with patch.dict(sys.modules, {"torch": fake_torch}):
            text, scores, truncated = eng.generate_with_status(
                "",
                "2+2?",
                max_new_tokens=64,
                json_mode=False,
                temperature=0.0,
            )
        self.assertEqual(text, "decoded-reply")
        self.assertEqual(scores.shape, (0,))
        self.assertFalse(truncated)
        self.assertFalse(mdl.last_kwargs["do_sample"])
        self.assertFalse(mdl.last_kwargs["output_scores"])
        self.assertFalse(eng.last_output_scores_enabled)
        self.assertNotIn("temperature", mdl.last_kwargs)
        self.assertEqual(mdl.last_kwargs["max_new_tokens"], 64)
        self.assertEqual(tok.last_messages, [{"role": "user", "content": "2+2?"}])
        self.assertEqual(
            eng.last_usage,
            {"prompt_tokens": 7, "completion_tokens": 4, "total_tokens": 11},
        )

        # Legacy json_mode=True keeps output_scores=True by default
        with patch.dict(sys.modules, {"torch": fake_torch}):
            eng.generate_with_status("Sys", "Hi", max_new_tokens=32, json_mode=True, temperature=0.3)
        self.assertTrue(mdl.last_kwargs["do_sample"])
        self.assertTrue(mdl.last_kwargs["output_scores"])
        self.assertTrue(eng.last_output_scores_enabled)
        self.assertEqual(mdl.last_kwargs["temperature"], 0.3)
        self.assertIn("intent_category", tok.last_messages[0]["content"])

        # Explicit compute_scores override wins in both modes
        with patch.dict(sys.modules, {"torch": fake_torch}):
            eng.generate_with_status("", "Hi", json_mode=False, temperature=0.0, compute_scores=True)
        self.assertTrue(mdl.last_kwargs["output_scores"])
        with patch.dict(sys.modules, {"torch": fake_torch}):
            eng.generate_with_status("Sys", "Hi", json_mode=True, temperature=0.2, compute_scores=False)
        self.assertFalse(mdl.last_kwargs["output_scores"])

    def test_generate_with_status_clears_last_usage_on_error(self) -> None:
        eng, _tok, mdl = _make_fake_engine()
        eng.last_usage = {"prompt_tokens": 9, "completion_tokens": 9, "total_tokens": 18}
        fake_torch = _make_fake_torch()
        mdl.fail_exc = fake_torch.cuda.OutOfMemoryError("oom")
        with patch.dict(sys.modules, {"torch": fake_torch}):
            with self.assertRaises(RuntimeError):
                eng.generate_with_status("", "hi", json_mode=False, temperature=0.0)
        self.assertIsNone(eng.last_usage)

    def test_load_dataset_per_category_limit_samples_one_per_category(self) -> None:
        cases, meta = load_dataset(per_category_limit=1)
        self.assertEqual(len(cases), 6)
        self.assertEqual(len({c.category for c in cases}), 6)
        self.assertEqual(meta["selected_count"], 6)

    def test_try_load_local_qwen_enforces_offline_flags_and_local_files_only(self) -> None:
        captured: dict[str, object] = {}

        class _FakeEngineCtor:
            def __init__(self, *, local_files_only: bool = False):
                captured["local_files_only"] = local_files_only
                captured["HF_HUB_OFFLINE"] = os.environ.get("HF_HUB_OFFLINE")
                captured["TRANSFORMERS_OFFLINE"] = os.environ.get("TRANSFORMERS_OFFLINE")

        fake_mod = types.SimpleNamespace(LocalInferenceEngine=_FakeEngineCtor)
        with (
            patch.dict(sys.modules, {"app.local_ml": fake_mod}),
            patch.dict(os.environ, {"HF_HUB_OFFLINE": "0", "TRANSFORMERS_OFFLINE": "0"}, clear=False),
        ):
            try_load_local_qwen_engine(local_inference_enabled=True, local_files_only=True)

        self.assertTrue(captured["local_files_only"])
        self.assertEqual(captured["HF_HUB_OFFLINE"], "1")
        self.assertEqual(captured["TRANSFORMERS_OFFLINE"], "1")

    def test_cuda_memory_reporting_distinguishes_allocated_reserved_and_device_free(self) -> None:
        from app.benchmark.runner import _collect_local_runtime_info, _snapshot_cuda_before
        from app.providers.registry import ProviderRegistry

        mib = 1024 * 1024
        fake_cuda = types.SimpleNamespace(
            is_available=lambda: True,
            reset_peak_memory_stats=lambda _idx: None,
            get_device_properties=lambda _idx: types.SimpleNamespace(total_memory=6140 * mib),
            get_device_name=lambda _idx: "Fake RTX",
            memory_allocated=lambda _idx: 2950 * mib,
            memory_reserved=lambda _idx: 3800 * mib,
            max_memory_allocated=lambda _idx: 3400 * mib,
            max_memory_reserved=lambda _idx: 4100 * mib,
            mem_get_info=lambda _idx: (2000 * mib, 6140 * mib),
        )
        fake_torch = types.SimpleNamespace(__version__="2.5.1+cu121", cuda=fake_cuda)
        with patch.dict(sys.modules, {"torch": fake_torch}):
            before = _snapshot_cuda_before()
            info = _collect_local_runtime_info(ProviderRegistry(), [], stage_cuda_before=before)

        cuda = info["cuda"]
        self.assertEqual(cuda["allocated_before_mb"], 2950.0)
        self.assertEqual(cuda["allocated_after_mb"], 2950.0)
        self.assertEqual(cuda["peak_allocated_mb"], 3400.0)
        self.assertEqual(cuda["reserved_before_mb"], 3800.0)
        self.assertEqual(cuda["reserved_after_mb"], 3800.0)
        self.assertEqual(cuda["peak_reserved_mb"], 4100.0)
        self.assertEqual(cuda["device_free_before_mb"], 2000.0)
        self.assertEqual(cuda["device_free_after_mb"], 2000.0)
        self.assertEqual(cuda["device_total_vram_mb"], 6140.0)


class TestPhase62LocalProviderForwarding(unittest.IsolatedAsyncioTestCase):
    async def test_forwarding_raw_text_generic_json_and_legacy_envelope(self) -> None:
        recorded: list[dict[str, object]] = []

        class _FullEngine:
            model_id = "Qwen/Qwen2.5-1.5B-Instruct"
            device = "cuda"
            dtype = "bfloat16"
            max_context_tokens = 4096
            local_files_only = True
            last_usage = None

            def generate_with_status(
                self,
                system_prompt,
                user_prompt,
                max_new_tokens=None,
                conversation_history=None,
                *,
                json_mode=True,
                temperature=None,
            ):
                recorded.append({
                    "system": system_prompt,
                    "prompt": user_prompt,
                    "max_new_tokens": max_new_tokens,
                    "history": conversation_history,
                    "json_mode": json_mode,
                    "temperature": temperature,
                })
                self.last_usage = {"prompt_tokens": 12, "completion_tokens": 5, "total_tokens": 17}
                return '{"status":"ok"}', np.array([], dtype=np.float32), False

        provider = LocalEngineProvider(_FullEngine())

        # 1. Text request -> json_mode=False, forwards max_tokens + temperature, reported usage
        r_text = await provider.generate(
            InferenceRequest(
                messages=(ChatMessage(role="user", content="READY"),),
                model="Qwen/Qwen2.5-1.5B-Instruct",
                max_tokens=128,
                temperature=0.0,
                response_format=ResponseFormatSpec(type="text"),
            )
        )
        self.assertFalse(recorded[-1]["json_mode"])
        self.assertEqual(recorded[-1]["max_new_tokens"], 128)
        self.assertEqual(recorded[-1]["temperature"], 0.0)
        self.assertFalse(r_text.usage.estimated)
        self.assertEqual(r_text.usage.prompt_tokens, 12)
        self.assertEqual(r_text.usage.completion_tokens, 5)

        # 2. Generic JSON request -> uses RFC 8259 directive with json_mode=False (no AIStructuredOutput clash)
        await provider.generate(
            InferenceRequest(
                messages=(ChatMessage(role="user", content="Return status ok"),),
                model="Qwen/Qwen2.5-1.5B-Instruct",
                max_tokens=200,
                temperature=0.0,
                response_format=ResponseFormatSpec(type="json_object"),
            )
        )
        self.assertFalse(recorded[-1]["json_mode"])
        self.assertIn("RFC 8259 JSON object", recorded[-1]["system"])
        self.assertNotIn("intent_category", recorded[-1]["system"])

        # 3. Legacy gateway envelope request -> keeps json_mode=True
        await provider.generate(
            InferenceRequest(
                messages=(
                    ChatMessage(role="system", content='Return {"intent_category": "...", "confidence_score": 0.9}'),
                    ChatMessage(role="user", content="Hello"),
                ),
                model="Qwen/Qwen2.5-1.5B-Instruct",
                max_tokens=256,
                temperature=0.2,
                response_format=ResponseFormatSpec(type="json_object"),
            )
        )
        self.assertTrue(recorded[-1]["json_mode"])

    async def test_legacy_minimal_engine_omits_unsupported_optional_kwargs(self) -> None:
        class _MinimalStatusEngine:
            model_id = "legacy-minimal"

            def generate_with_status(self, ctx, prompt):
                return f"ok:{prompt}", np.array([], dtype=np.float32), False

        provider = LocalEngineProvider(_MinimalStatusEngine())
        resp = await provider.generate(
            InferenceRequest(
                messages=(ChatMessage(role="user", content="ping"),),
                model="legacy-minimal",
                max_tokens=100,
                temperature=0.0,
                response_format=ResponseFormatSpec(type="text"),
            )
        )
        self.assertEqual(resp.content, "ok:ping")
        self.assertTrue(resp.usage.estimated)

        class _MinimalGenerateOnlyEngine:
            model_id = "legacy-gen-only"

            def generate(self, ctx, prompt):
                return f"gen:{prompt}", np.array([], dtype=np.float32)

        provider2 = LocalEngineProvider(_MinimalGenerateOnlyEngine())
        resp2 = await provider2.generate(
            InferenceRequest(
                messages=(ChatMessage(role="user", content="pong"),),
                model="legacy-gen-only",
                max_tokens=100,
                temperature=0.0,
                response_format=ResponseFormatSpec(type="text"),
            )
        )
        self.assertEqual(resp2.content, "gen:pong")
        self.assertTrue(resp2.usage.estimated)

    async def test_local_benchmark_report_records_runtime_metadata_and_no_ttft(self) -> None:
        class _ReportingEngine:
            model_id = "Qwen/Qwen2.5-1.5B-Instruct"
            device = "cpu"
            dtype = "bfloat16"
            max_context_tokens = 4096
            local_files_only = True
            last_usage = None

            def generate_with_status(
                self, ctx, prompt, max_new_tokens=None, conversation_history=None, *, json_mode=True, temperature=None
            ):
                self.last_usage = {"prompt_tokens": 10, "completion_tokens": 3, "total_tokens": 13}
                return "150", np.array([], dtype=np.float32), False

        case = BenchmarkCase(
            case_id="loc_meta_01",
            category="general_reasoning",
            difficulty="easy",
            messages=(ChatMessage(role="user", content="150 minutes?"),),
            expected_behavior="150",
            criteria=EvaluationCriteria(must_contain_all=("150",)),
        )
        reg, targets, pt = build_local_qwen_registry(_ReportingEngine())
        rep = await run_benchmark(
            reg,
            targets,
            [case],
            BenchmarkRunConfig(mode="local", stream=False),
            pricing_table=pt,
        )
        await reg.close_all()

        self.assertEqual(rep.results[0].usage_source, "reported")
        self.assertIsNone(rep.results[0].ttft_ms)
        self.assertEqual(rep.summaries[0].result_kind, "local_model")
        self.assertFalse(rep.summaries[0].is_mock)
        self.assertIn("local_runtime", rep.environment)
        md = render_markdown_report(rep)
        self.assertIn("## Hardware & Inference Configuration", md)
        self.assertIn("`local_model`", md)
        self.assertIn("deterministic rule checks", md)


if __name__ == "__main__":
    unittest.main()
