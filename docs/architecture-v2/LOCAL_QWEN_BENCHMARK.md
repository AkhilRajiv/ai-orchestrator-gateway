# Local Qwen2.5-1.5B Benchmark Report (Zero-Cost Baseline)

> **Scope notice:** This document records a **local in-process model benchmark only** (`result_kind="local_model"`, `is_mock=False`). It is **NOT** a cloud-provider comparison, **NO** external API calls were made, **NO** models were downloaded, and total project spend was **₹0**. Production routing (`app/router.py`, `app/config.py`) was not modified. Raw prompts and raw generated responses are intentionally excluded.

## 1. Hardware & Model Configuration

- **Host:** Windows 11 (`10.0.26300-SP0`), Python `3.12.4`, `12` CPUs
- **GPU:** `NVIDIA GeForce RTX 4050 Laptop GPU` (`6140.5 MiB` total device VRAM)
- **ML Stack:** `torch 2.5.1+cu121`, `transformers 5.9.0`
- **Model:** `Qwen/Qwen2.5-1.5B-Instruct` loaded strictly from local cache (`D:\projects\ai-orchestrator\hf_cache`, `HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`, `local_files_only=True`)
- **Inference settings:** `dtype=bfloat16`, `max_ctx=32768`, greedy decoding (`temperature=0.0` → `do_sample=False`), `stream=False`, `concurrency=1`, `max_retries=0`
- **Prompting policy:** Raw-text mode (`json_mode=False`) for text cases; RFC 8259 JSON directive with `json_mode=False` for generic JSON cases (legacy gateway `AIStructuredOutput` envelope remains unchanged when `json_mode=True`).
- **Dataset:** `default_60.json` (`aog-benchmark-default-60`, v1.0) — 60 synthetic, PII-free cases across 6 categories (10 each).

## 2. Full 60-Case Baseline Results (`local_qwen_full60`)

Baseline executed before Phase 6.3 disabled `output_scores` in raw-text benchmark mode (`--timeout 150`, wall time `4m 37s`):

| Metric | Value |
| :--- | :--- |
| Requests (`ok / fail / skip`) | **60 / 0 / 0** (`100.0%` success, `0` timeouts, `0` truncations) |
| Deterministic correctness | **83.3%** (`50 / 60`) |
| Strict/parsed JSON validity | **90.0%** (`9 / 10`) |
| Latency (`mean / median / p95`) | `4265.52 / 1420.88 / 17057.2 ms` |
| Throughput (`median / mean`, range) | `19.12 / 18.91 tok/s` (`13.14 – 22.59 tok/s`) |
| Time to First Token (TTFT) | `N/A` (local in-process engine does not stream) |
| Token usage (`reported / estimated / missing`) | `60 / 0 / 0` (`3,899` prompt, `4,791` completion; mean `64.98 / 79.85`) |
| Estimated USD cost | `N/A` (local compute; ₹0 external API spend, no invented pricing) |

### Category-Wise Deterministic Correctness (60-Case Baseline)

| Category | Passed | Rate | JSON Valid | Failed Case IDs (Deterministic Rule) |
| :--- | :---: | :---: | :---: | :--- |
| `coding_debugging` | 10 / 10 | 100.0% | `N/A` | *(None — syntax/substring checks only, not unit-test execution)* |
| `summarization` | 10 / 10 | 100.0% | `N/A` | *(None)* |
| `instruction_following` | 8 / 10 | 80.0% | `N/A` | `inst_04` (1 line vs exact 2), `inst_06` (22 words vs max 20) |
| `multi_turn_context` | 8 / 10 | 80.0% | `N/A` | `mt_06` (11 words vs max 10), `mt_10` (contained forbidden `"legacy"`) |
| `structured_json` | 8 / 10 | 80.0% | 9 / 10 (90.0%) | `json_09` (`json_exact:audit` expected `True`), `json_10` (markdown fence rejected) |
| `general_reasoning` | 6 / 10 | 60.0% | `N/A` | `reason_01` (`150`), `reason_04` (`no`), `reason_07` (`1/2`/`0.5`/`50%`), `reason_10` (`3`/`2`) |

> **Quality disclaimer:** Deterministic pass rates measure rule compliance (exact keys, types, line/word limits, Python AST syntax, required/forbidden substrings). They do **not** replace human grading or sandboxed functional code tests.

## 3. GPU Memory Investigation & Phase 6.3 Optimization

### Root Cause of `reserved_after = 6630.0 MiB` on a `6140.5 MiB` GPU
- In the 60-case baseline, **live allocated tensors stayed flat** (`2945.3 → 2961.5 MiB`, `+16.2 MiB`), confirming no tensor leak. However, `peak_alloc` reached `3925.6 MiB` and PyTorch's caching allocator grew `reserved_after` to **`6630.0 MiB`** (`489.5 MiB` above physical VRAM via Windows WDDM shared GPU memory).
- Cause: `LocalInferenceEngine.generate_with_status()` unconditionally passed `output_scores=True` and called `compute_transition_scores(..., normalize_logits=True)`. For Qwen2.5 (vocab size `151,936`), each generated step retains a `[1, 151936]` logit tensor plus `log_softmax` intermediates; variable-length generations fragment the CUDA caching allocator pool.
- Benchmark runs do **not** use transition scores — exact token counts come directly from `model_inputs.input_ids.shape[1]` and `generated_tokens.numel()`.

### Fix Applied (Zero Legacy Behavior Change)
- Added optional `compute_scores: bool | None = None` to `LocalInferenceEngine.generate_with_status()` and `generate()`.
- When `compute_scores is None`, it defaults to `bool(json_mode)`:
  - Legacy gateway (`json_mode=True`): keeps `output_scores=True` and transition-score extraction unchanged.
  - Raw-text / generic JSON benchmark mode (`json_mode=False`): sets `output_scores=False` and skips `compute_transition_scores()`, releasing local GPU tensor references in a `finally` block without calling `torch.cuda.empty_cache()` after every request.
- Expanded CUDA reporting in `app/benchmark/runner.py` and `report.py` to distinguish **allocated**, **reserved**, **peak allocated**, **peak reserved**, and **device-reported** (`torch.cuda.mem_get_info(0)`) total/free memory.

### Six-Case Validation Comparison (`output_scores=True` vs `output_scores=False`)

| Metric | Prior 6-Case (`local_qwen_smoke6`, `output_scores=True`) | Phase 6.3 6-Case (`local_qwen_smoke6_p63`, `output_scores=False`) |
| :--- | :---: | :---: |
| Ok / Fail / Skip | `6 / 0 / 0` | `6 / 0 / 0` |
| Deterministic correctness | `83.3%` (`5 / 6`) | `83.3%` (`5 / 6`) |
| JSON validity | `100.0%` (`1 / 1`) | `100.0%` (`1 / 1`) |
| Prompt / Completion tokens | `357 / 470` | `357 / 470` (identical) |
| Median latency | `5687.72 ms` | `2757.28 ms` (`-51.5%`) |
| Median throughput | `8.38 tok/s` | `15.9 tok/s` (`+89.7%`) |
| Allocated VRAM (`before → after`) | `2945.3 → 2961.5 MiB` (`+16.2 MiB`) | `2945.3 → 2953.4 MiB` (`+8.1 MiB`) |
| Peak allocated VRAM | `3576.6 MiB` | `2970.0 MiB` (`-606.6 MiB`) |
| Reserved VRAM (`before → after`, peak) | `3134.0 → 3956.0 MiB` *(peak unrecorded)* | `3134.0 → 3160.0 MiB` (`peak=3160.0 MiB`, `-796.0 MiB`) |
| Device-reported free VRAM | *(not recorded)* | `1946.0 → 1892.0 MiB` of `6140.5 MiB` |
| Wall time (incl. model load) | `2m 01s` | `1m 02s` |

### Limitations
- Per Phase 6.3 scope, the full 60-case benchmark was **not** rerun after disabling `output_scores`, because the six-case run verified identical token counts, output lengths, and deterministic pass/fail outcomes. The historical 60-case `reserved_after=6630.0 MiB` figure reflects the **pre-optimization** (`output_scores=True`) baseline; long 60-case allocator behavior with `output_scores=False` has not yet been re-measured.
- On Windows WDDM GPUs, `torch.cuda.memory_reserved(0)` can still exceed physical VRAM (`mem_get_info` total) under fragmented workloads even when live `allocated` memory fits comfortably.
- Local artifacts remain on disk under ignored directory `benchmark_reports/` (`local_qwen_smoke6.*`, `local_qwen_full60.*`, `local_qwen_smoke6_p63.*`).

## 4. Reproduction Command (Offline, ₹0)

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

# Six-case validation (1 per category)
.\venv\Scripts\python.exe -m app.benchmark.cli --mode local --per-category-limit 1 --no-stream --concurrency 1 --timeout 60 --output-dir benchmark_reports --prefix local_qwen_smoke6

# Full 60-case local benchmark
.\venv\Scripts\python.exe -m app.benchmark.cli --mode local --no-stream --concurrency 1 --timeout 150 --output-dir benchmark_reports --prefix local_qwen_full60
```
