# ADR-006: Optional Local Inference Architecture (HTTP Worker)

- **Status:** Approved (2026-12-23)
- **Scope:** Local GPU execution, gateway packaging, and frontend hardware reporting

## Context & Problem

`app/main.py` unconditionally instantiates `LocalInferenceEngine()` (`app/local_ml.py`), which imports `torch` and `transformers`, hardcodes `Qwen/Qwen2.5-1.5B-Instruct`, and assumes an RTX 4050 GPU on Windows. This blocks CPU-only Docker builds, CI testing, multi-worker scaling (duplicate VRAM loads), and clean Linux deployments.

## Options Considered

1. **Keep in-process `LocalInferenceEngine` mandatory**
2. **Make `LocalInferenceEngine` an optional in-process Python extra**
3. **Run local inference as an optional standalone HTTP worker (OpenAI-compatible)**

## Decision

Adopt **Option 3**:
- The **core gateway image** MUST contain **zero** mandatory dependencies on CUDA, PyTorch, Transformers, or local model weights, and MUST boot cleanly with no GPU present.
- Local inference runs as an **optional external HTTP service** registered in `ProviderRegistry`:
  - Either a standard server (**Ollama**, **vLLM**, **llama.cpp**) via `OpenAICompatibleAdapter`, **or**
  - An optional thin FastAPI worker wrapping existing `app/local_ml.py` (`Qwen/Qwen2.5-1.5B-Instruct`) for deployments that want BF16 logit-confidence metrics.
- Concurrency protection (single-flight lock / VRAM queue) lives **inside the local worker** (plus Redis distributed capacity cap at the gateway), never as a single-process `asyncio.Semaphore` assumed to represent global hardware.
- Frontend GPU/hardware panels render **only** from discovered provider capabilities reported by admin APIs — never hardcoded `RTX 4050`, `Qwen2.5-1.5B`, or Windows paths.

## Rationale

True device independence requires a network boundary between the orchestration control plane and GPU execution. Multiple gateway replicas can share one GPU worker safely without multiplying VRAM usage, and cloud deploys stay lightweight.

## Consequences & Trade-offs

- **Positive:** Fast CPU-only Docker builds, zero HF downloads for core gateway, multi-worker safety, easy swap between Ollama/vLLM/Qwen worker.
- **Negative:** Small local HTTP hop (~1–5 ms) and one extra container/process when running local inference.

## Reconsideration Conditions

Revisit only if an embedded single-process edge deployment explicitly requires zero-IPC in-process tensor execution.
