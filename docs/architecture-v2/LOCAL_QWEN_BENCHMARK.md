# Local Qwen2.5-1.5B Benchmark Report (Zero-Cost Baseline & Optimized Run)

> **Scope notice:** This document records **local in-process model benchmarks only** (`result_kind="local_model"`, `is_mock=False`). It is **NOT** a cloud-provider comparison, **NO** external API calls were made, **NO** models were downloaded, and total project spend was **₹0**. Production routing (`app/router.py`, `app/config.py`) was not modified. Raw prompts, raw generated responses, and JSON/Markdown artifacts remain local under ignored `benchmark_reports/`.

## 1. Hardware & Model Configuration

- **Host:** Windows 11 (`10.0.26300-SP0`), Python `3.12.4`, `12` CPUs
- **GPU:** `NVIDIA GeForce RTX 4050 Laptop GPU` (`6140.5 MiB` total device VRAM)
- **ML Stack:** `torch 2.5.1+cu121`, `transformers 5.9.0`
- **Model:** `Qwen/Qwen2.5-1.5B-Instruct` loaded strictly from local cache (`D:\projects\ai-orchestrator\hf_cache`, `HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`, `local_files_only=True`)
- **Inference settings:** `dtype=bfloat16`, `max_ctx=32768`, greedy decoding (`temperature=0.0` → `do_sample=False`), `stream=False`, `concurrency=1`, `max_retries=0`
- **Prompting policy:** Raw-text mode (`json_mode=False`) for text cases; RFC 8259 JSON directive with `json_mode=False` for generic JSON cases (legacy gateway `AIStructuredOutput` envelope remains unchanged when `json_mode=True`).
- **Dataset:** `default_60.json` (`aog-benchmark-default-60`, v1.0) — 60 synthetic, PII-free cases across 6 categories (10 each).

## 2. Full 60-Case Comparison: Original Baseline vs. Post-Optimization

All numbers below are **measured** directly from `benchmark_reports/local_qwen_full60.json` (git `5724e2d`, `output_scores=True`) and `benchmark_reports/local_qwen_full60_p64.json` (git `e50180b`, `output_scores=False`). Exact **60/60 per-case parity** was verified across `status`, `correct`, `json_valid`, `prompt_tokens`, `completion_tokens`, `output_char_len`, and `finish_reason` (`0` diffs).

| Metric | Baseline (`local_qwen_full60`, `output_scores=True`) | Optimized (`local_qwen_full60_p64`, `output_scores=False`) | Delta |
| :--- | :---: | :---: | :---: |
| Requests (`ok / fail / skip`) | `60 / 0 / 0` (`100.0%`) | `60 / 0 / 0` (`100.0%`) | `0` (`0.0%`) |
| Timeouts / Truncations | `0 / 0` | `0 / 0` | `0` |
| Deterministic correctness | `83.3%` (`50 / 60`) | `83.3%` (`50 / 60`) | `0.0%` (exact parity) |
| Strict/parsed JSON validity | `90.0%` (`9 / 10`) | `90.0%` (`9 / 10`) | `0.0%` (exact parity) |
| Prompt / Completion tokens (`reported`) | `3,899 / 4,791` (mean `64.98 / 79.85`) | `3,899 / 4,791` (mean `64.98 / 79.85`) | Exact parity |
| Estimated / Missing usage counts | `0 / 0` | `0 / 0` | `0` |
| Latency — Mean | `4265.52 ms` | `4089.74 ms` | `-175.78 ms` (`-4.1%`) |
| Latency — Median | `1420.88 ms` | `1393.49 ms` | `-27.39 ms` (`-1.9%`) |
| Latency — P95 | `17057.2 ms` | `15756.62 ms` | `-1300.58 ms` (`-7.6%`) |
| Throughput — Median | `19.12 tok/s` | `19.56 tok/s` | `+0.44 tok/s` (`+2.3%`) |
| Throughput — Mean (Min–Max) | `18.91 tok/s` (`13.14 – 22.59`) | `19.46 tok/s` (`16.65 – 21.85`) | `+0.55 tok/s` (min `+26.7%`) |
| Time to First Token (TTFT) | `N/A` (non-streaming local engine) | `N/A` (non-streaming local engine) | — |
| Estimated USD cost | `N/A` (local compute; ₹0 API spend) | `N/A` (local compute; ₹0 API spend) | — |
| Allocated VRAM (`before → after`) | `2945.3 → 2961.5 MiB` (`+16.2 MiB`) | `2945.3 → 2961.5 MiB` (`+16.2 MiB`) | Exact match |
| Peak allocated VRAM | `3925.6 MiB` | **`2976.6 MiB`** | **`-949.0 MiB` (`-24.2%`)** |
| Reserved VRAM (`before → after`) | `3134.0 → 6630.0 MiB` | **`3134.0 → 3160.0 MiB`** | **`-3470.0 MiB` (`-52.3%`)** |
| Peak reserved VRAM | *(not recorded in pre-6.3 schema)* | **`3160.0 MiB`** | Now measured |
| Device total VRAM (`mem_get_info`) | `6140.5 MiB` *(device props)* | `6140.5 MiB` | Same |
| Device-reported free VRAM (`before → after`) | *(not recorded in pre-6.3 schema)* | `1946.0 → 1884.0 MiB` (`-62.0 MiB`) | Now measured |
| Wall time (incl. model load) | `4m 37s` | `4m 30s` | `-7s` |

### Category-Wise Deterministic Correctness (Identical in Both 60-Case Runs)

| Category | Passed | Rate | JSON Valid | Failed Case IDs (Deterministic Rule) |
| :--- | :---: | :---: | :---: | :--- |
| `coding_debugging` | 10 / 10 | 100.0% | `N/A` | *(None — syntax/substring checks only, not unit-test execution)* |
| `summarization` | 10 / 10 | 100.0% | `N/A` | *(None)* |
| `instruction_following` | 8 / 10 | 80.0% | `N/A` | `inst_04` (1 line vs exact 2), `inst_06` (22 words vs max 20) |
| `multi_turn_context` | 8 / 10 | 80.0% | `N/A` | `mt_06` (11 words vs max 10), `mt_10` (contained forbidden `"legacy"`) |
| `structured_json` | 8 / 10 | 80.0% | 9 / 10 (90.0%) | `json_09` (`json_exact:audit` expected `True`), `json_10` (markdown fence rejected) |
| `general_reasoning` | 6 / 10 | 60.0% | `N/A` | `reason_01` (`150`), `reason_04` (`no`), `reason_07` (`1/2`/`0.5`/`50%`), `reason_10` (`3`/`2`) |

> **Quality disclaimer:** Deterministic pass rates measure rule compliance (exact keys, types, line/word limits, Python AST syntax, required/forbidden substrings). They do **not** measure subjective human answer quality or sandboxed functional code correctness.

## 3. GPU Memory Root Cause, Optimization & Remaining Limitations

### Root Cause
- In the baseline 60-case run, live PyTorch `allocated` memory stayed flat (`2945.3 → 2961.5 MiB`, `+16.2 MiB`), showing no tensor leak, while `peak_allocated` spiked to `3925.6 MiB` and `reserved_after` climbed to **`6630.0 MiB`** (`489.5 MiB` above physical `6140.5 MiB` VRAM via Windows WDDM shared GPU memory).
- Cause: `LocalInferenceEngine.generate_with_status()` unconditionally passed `output_scores=True` and invoked `compute_transition_scores(..., normalize_logits=True)`. For Qwen2.5 (vocab size `151,936`), each generated token retained a `[1, 151936]` logit tensor plus `log_softmax` intermediates, fragmenting PyTorch's CUDA caching allocator across variable-length prompts.

### Optimization (Zero Legacy Behavior Change)
- Added optional `compute_scores: bool | None = None` to `LocalInferenceEngine.generate_with_status()` and `generate()` (default `None` resolves to `bool(json_mode)`):
  - Raw-text / generic JSON benchmark mode (`json_mode=False`): disables `output_scores` and skips `compute_transition_scores()`, releasing local tensor references in a `finally` block without calling `torch.cuda.empty_cache()` after every request.
  - Legacy gateway (`json_mode=True`): preserves `output_scores=True` and transition-score extraction unchanged for `confidence_engine`.
- Result across the full 60-case optimized run: `reserved_after` dropped from `6630.0 MiB` to **`3160.0 MiB`** (`peak_reserved=3160.0 MiB`, `2980.5 MiB` below physical VRAM), and `peak_allocated` dropped from `3925.6 MiB` to **`2976.6 MiB`**, eliminating the WDDM overflow completely while preserving exact 60/60 output parity.

### Remaining GPU-Memory Limitations
- **Legacy `json_mode=True` gateway path:** Still runs with `output_scores=True` because `confidence_engine` consumes transition scores; sustained variable-length legacy gateway traffic on 6 GB VRAM may still experience higher allocator peaks or fragmentation.
- **Shared host GPU usage:** Before the benchmark loop started, `mem_get_info` reported `1946.0 MiB` free out of `6140.5 MiB` total while PyTorch had reserved `3134.0 MiB` (meaning ~`1060.5 MiB` was occupied by Windows display/other GPU contexts outside PyTorch). Device-reported free memory finished at `1884.0 MiB` (`-62.0 MiB`).
- **Windows WDDM caching behavior:** Under heavy concurrent or longer-context workloads (`max_ctx=32768`), `torch.cuda.memory_reserved(0)` can still expand beyond physical VRAM via WDDM shared memory even when live `allocated` memory fits comfortably.
- **Prior 6-case validation:** `local_qwen_smoke6.*` (`output_scores=True`, `8.38 tok/s` med, `3576.6 MiB` peak alloc, `3956.0 MiB` reserved) and `local_qwen_smoke6_p63.*` (`output_scores=False`, `15.9 tok/s` med, `2970.0 MiB` peak alloc, `3160.0 MiB` reserved) remain preserved locally under ignored `benchmark_reports/`.

## 4. Exact Reproduction Command (Offline, ₹0)

```powershell
$env:PYTHONDONTWRITEBYTECODE = "1"
$env:APP_ENV = "test"
$env:GROQ_API_KEY = " "  # Non-empty placeholder prevents load_dotenv() from loading .env
$env:EMBEDDING_MODE = "disabled"
$env:POSTGRES_ENABLED = "false"
$env:LOCAL_INFERENCE_ENABLED = "true"
$env:HF_HOME = "D:\projects\ai-orchestrator\hf_cache"
$env:TORCH_HOME = "D:\projects\ai-orchestrator\hf_cache\torch"
$env:HF_HUB_OFFLINE = "1"
$env:TRANSFORMERS_OFFLINE = "1"

# Full 60-case optimized local benchmark (output_scores=False)
.\venv\Scripts\python.exe -m app.benchmark.cli --mode local --no-stream --concurrency 1 --timeout 150 --output-dir benchmark_reports --prefix local_qwen_full60_p64
```
