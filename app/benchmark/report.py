"""Benchmark report rendering (JSON + Markdown) and multi-run comparison (Phase 3.5)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from app.benchmark.models import BenchmarkReport
from app.providers.base import redact_secrets


def _fmt(val: Any, suffix: str = "") -> str:
    if val is None:
        return "N/A"
    return f"{val}{suffix}"


def _fmt_pct(val: float | None) -> str:
    if val is None:
        return "N/A"
    return f"{val * 100.0:.1f}%"


def render_json_report(report: BenchmarkReport) -> str:
    """Serializes ``BenchmarkReport`` as deterministic, secret-redacted JSON."""
    raw = json.dumps(report.to_dict(), indent=2, sort_keys=True)
    return redact_secrets(raw)


def render_markdown_report(report: BenchmarkReport) -> str:
    """Renders a readable Markdown benchmark report with explicit N/A for missing metrics."""
    lines: list[str] = [
        f"# LLM Provider Benchmark Report (`{report.mode}` mode)",
        "",
    ]
    if report.mock_only or report.contains_mock_results:
        lines.extend([
            "> **MOCK FIXTURE RESULTS — NOT REAL MODEL PERFORMANCE:** One or more targets are "
            "deterministic offline `MockProvider` fixtures. These numbers validate evaluation "
            "correctness, streaming, error/timeout handling, and cost math only. Do NOT treat "
            "correctness, latency, TTFT, throughput, or synthetic rates as real LLM performance.",
            "",
        ])
    lines.extend([
        f"- **Generated:** {report.generated_at}",
        f"- **Schema Version:** {report.schema_version}",
        f"- **Result Classification:** `{'mock_only' if report.mock_only else ('contains_mock' if report.contains_mock_results else report.mode)}`",
        f"- **Python / Platform:** {report.environment.get('python_version', 'N/A')} / {report.environment.get('platform', 'N/A')}",
        f"- **Git SHA:** {report.environment.get('git_sha') or 'N/A'}",
        f"- **Dataset Cases:** {report.dataset_summary.get('selected_count', report.config.get('case_count', 'N/A'))} (v{report.dataset_summary.get('dataset_version', 'N/A')})",
        f"- **Stream / Concurrency / Timeout / Retries:** {report.config.get('stream')} / {report.config.get('concurrency')} / {report.config.get('timeout_seconds')}s / {report.config.get('max_retries', 0)}",
        "",
        "## Provider Summary",
        "",
        "| Provider | Model | Kind | Privacy | Ok / Fail / Skip | Success | Timeouts | 429s | Mean / Med / P95 Latency | Med TTFT | Tok/s (Med) | Correct | JSON Valid | Mean Cost (USD) |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ])

    for s in report.summaries:
        lat = f"{_fmt(s.latency.mean_ms)} / {_fmt(s.latency.median_ms)} / {_fmt(s.latency.p95_ms)} ms"
        cost_str = (
            f"${s.cost.mean_cost_per_request_usd}"
            if s.cost.mean_cost_per_request_usd is not None
            else "N/A"
        )
        lines.append(
            f"| `{s.provider_id}` | `{s.model}` | `{s.result_kind}` | `{s.privacy_tier}` "
            f"| {s.successful_requests}/{s.failed_requests}/{s.skipped_requests} "
            f"| {_fmt_pct(s.success_rate)} | {s.timeout_count} | {s.rate_limit_count} "
            f"| {lat} | {_fmt(s.ttft.median_ms, ' ms')} | {_fmt(s.tokens_per_second_median)} "
            f"| {_fmt_pct(s.quality.correctness_rate)} | {_fmt_pct(s.quality.json_validity_rate)} "
            f"| {cost_str} |"
        )

    lines.extend(["", "## Token Usage Breakdown", ""])
    lines.append("| Provider | Reported | Estimated | Missing | Total Prompt | Total Completion | Mean Prompt | Mean Completion |")
    lines.append("|---|---|---|---|---|---|---|---|")
    for s in report.summaries:
        t = s.tokens
        lines.append(
            f"| `{s.provider_id}` | {t.reported_usage_count} | {t.estimated_usage_count} | {t.missing_usage_count} "
            f"| {_fmt(t.total_prompt_tokens)} | {_fmt(t.total_completion_tokens)} "
            f"| {_fmt(t.mean_prompt_tokens)} | {_fmt(t.mean_completion_tokens)} |"
        )

    lines.extend(["", "## Missing / Unsupported Capabilities", ""])
    for s in report.summaries:
        miss = ", ".join(s.missing_capabilities) if s.missing_capabilities else "None declared missing"
        lines.append(f"- **`{s.provider_id}` (`{s.model}`):** {miss}")

    local_runtime = report.environment.get("local_runtime")
    if isinstance(local_runtime, dict):
        lines.extend(["", "## Hardware & Inference Configuration", ""])
        lines.append(f"- **CPU Count:** {_fmt(local_runtime.get('cpu_count'))}")
        lines.append(f"- **Offline Cache Only (`HF_HUB_OFFLINE=1`):** `{local_runtime.get('local_files_only')}`")
        if local_runtime.get("torch_version"):
            lines.append(f"- **PyTorch:** `{local_runtime['torch_version']}`")
        for m in local_runtime.get("models", []):
            lines.append(
                f"- **Model:** `{m.get('model_id')}` on `{m.get('device')}` "
                f"(dtype=`{_fmt(m.get('dtype'))}`, max_ctx=`{_fmt(m.get('max_context_tokens'))}`, "
                f"local_files_only=`{_fmt(m.get('local_files_only'))}`, "
                f"output_scores=`{_fmt(m.get('output_scores_enabled'))}`)"
            )
        cuda = local_runtime.get("cuda")
        if isinstance(cuda, dict):
            lines.append(
                f"- **GPU:** `{cuda.get('device_name')}` "
                f"(device_total=`{_fmt(cuda.get('device_total_vram_mb', cuda.get('total_vram_mb')))}` MiB, "
                f"device_free_before=`{_fmt(cuda.get('device_free_before_mb'))}` MiB, "
                f"device_free_after=`{_fmt(cuda.get('device_free_after_mb'))}` MiB)"
            )
            lines.append(
                f"- **PyTorch CUDA Allocator:** "
                f"allocated=`{_fmt(cuda.get('allocated_before_mb'))}` → `{_fmt(cuda.get('allocated_after_mb'))}` MiB "
                f"(peak=`{_fmt(cuda.get('peak_allocated_mb'))}` MiB), "
                f"reserved=`{_fmt(cuda.get('reserved_before_mb'))}` → `{_fmt(cuda.get('reserved_after_mb'))}` MiB "
                f"(peak=`{_fmt(cuda.get('peak_reserved_mb'))}` MiB)"
            )
        lines.append(
            "- _Evaluation note:_ Correctness and JSON validity reflect deterministic rule checks "
            "only (not subjective human answer-quality grading). TTFT is `N/A` because local "
            "in-process generation does not stream."
        )

    lines.extend(["", "## Trade-Off Analysis (No Automatic Winner)", ""])
    rec = report.recommendations
    lines.append(f"- **Evidence sufficient for selection:** `{rec.get('evidence_sufficient', False)}`")
    lines.append(f"- **Real model comparison allowed:** `{rec.get('real_model_comparison_allowed', False)}`")
    lines.append(f"- **Mock only:** `{rec.get('mock_only', report.mock_only)}`")
    lines.append(f"- **Ranking basis:** `{rec.get('ranking_basis', 'unknown')}`")
    lines.append(f"- **Production routing modified:** `{rec.get('production_routing_modified', False)}`")
    dims = rec.get("dimensions", {})
    for label, key in (
        ("Reliability", "reliability_order"),
        ("Median Latency", "median_latency_order"),
        ("Median TTFT", "median_ttft_order"),
        ("Correctness", "correctness_order"),
        ("Mean Cost", "mean_cost_order"),
    ):
        order = dims.get(key) or []
        lines.append(f"- **{label}:** {' > '.join(order) if order else 'N/A'}")

    for note in rec.get("tradeoff_notes", []):
        lines.append(f"- _Note:_ {note}")

    if report.warnings:
        lines.extend(["", "## Warnings", ""])
        for warning in report.warnings:
            lines.append(f"- {warning}")

    return redact_secrets("\n".join(lines) + "\n")


def _delta(curr: float | None, prev: float | None, digits: int = 4) -> float | None:
    if curr is None or prev is None:
        return None
    return round(curr - prev, digits)


def compare_reports(
    baseline_data: dict[str, Any],
    candidate_data: dict[str, Any],
) -> dict[str, Any]:
    """Compares two serialized JSON benchmark reports by ``(provider_id, model)``."""
    base_map = {
        (s["provider_id"], s["model"]): s for s in baseline_data.get("summaries", [])
    }
    cand_map = {
        (s["provider_id"], s["model"]): s for s in candidate_data.get("summaries", [])
    }
    all_keys = sorted(set(base_map) | set(cand_map))
    comparisons: list[dict[str, Any]] = []

    for key in all_keys:
        pid, model = key
        b = base_map.get(key)
        c = cand_map.get(key)
        if b is None or c is None:
            comparisons.append({
                "provider_id": pid,
                "model": model,
                "status": "added" if b is None else "removed",
            })
            continue
        comparisons.append({
            "provider_id": pid,
            "model": model,
            "status": "compared",
            "success_rate_delta": _delta(c.get("success_rate"), b.get("success_rate")),
            "median_latency_ms_delta": _delta(
                c.get("latency", {}).get("median_ms"),
                b.get("latency", {}).get("median_ms"),
                digits=2,
            ),
            "p95_latency_ms_delta": _delta(
                c.get("latency", {}).get("p95_ms"),
                b.get("latency", {}).get("p95_ms"),
                digits=2,
            ),
            "correctness_rate_delta": _delta(
                c.get("quality", {}).get("correctness_rate"),
                b.get("quality", {}).get("correctness_rate"),
            ),
            "json_validity_rate_delta": _delta(
                c.get("quality", {}).get("json_validity_rate"),
                b.get("quality", {}).get("json_validity_rate"),
            ),
        })

    base_contains_mock = bool(
        baseline_data.get("contains_mock_results")
        or any(s.get("is_mock") for s in baseline_data.get("summaries", []))
        or baseline_data.get("mode") == "offline"
    )
    cand_contains_mock = bool(
        candidate_data.get("contains_mock_results")
        or any(s.get("is_mock") for s in candidate_data.get("summaries", []))
        or candidate_data.get("mode") == "offline"
    )
    cmp_warnings: list[str] = []
    if base_contains_mock != cand_contains_mock:
        cmp_warnings.append(
            "Comparison mixes mock fixture results with non-mock results; deltas are NOT valid real-model comparisons."
        )
    elif base_contains_mock and cand_contains_mock:
        cmp_warnings.append(
            "Both reports contain offline mock fixture results; deltas verify pipeline determinism only."
        )

    return {
        "baseline_generated_at": baseline_data.get("generated_at"),
        "candidate_generated_at": candidate_data.get("generated_at"),
        "baseline_mode": baseline_data.get("mode"),
        "candidate_mode": candidate_data.get("mode"),
        "baseline_contains_mock": base_contains_mock,
        "candidate_contains_mock": cand_contains_mock,
        "warnings": cmp_warnings,
        "comparisons": comparisons,
    }


def write_report_files(
    report: BenchmarkReport,
    output_dir: str | Path,
    *,
    prefix: str = "benchmark",
) -> tuple[Path, Path]:
    """Writes secret-redacted JSON and Markdown reports to ``output_dir``."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    json_path = out / f"{prefix}.json"
    md_path = out / f"{prefix}.md"
    json_path.write_text(render_json_report(report), encoding="utf-8")
    md_path.write_text(render_markdown_report(report), encoding="utf-8")
    return json_path, md_path
