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
        f"- **Generated:** {report.generated_at}",
        f"- **Schema Version:** {report.schema_version}",
        f"- **Python / Platform:** {report.environment.get('python_version', 'N/A')} / {report.environment.get('platform', 'N/A')}",
        f"- **Git SHA:** {report.environment.get('git_sha') or 'N/A'}",
        f"- **Dataset Cases:** {report.dataset_summary.get('selected_count', report.config.get('case_count', 'N/A'))} (v{report.dataset_summary.get('dataset_version', 'N/A')})",
        f"- **Stream / Concurrency / Timeout:** {report.config.get('stream')} / {report.config.get('concurrency')} / {report.config.get('timeout_seconds')}s",
        "",
        "## Provider Summary",
        "",
        "| Provider | Model | Privacy | Ok / Fail / Skip | Success | Timeouts | 429s | Mean / Med / P95 Latency | Med TTFT | Tok/s (Med) | Correct | JSON Valid | Mean Cost (USD) |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]

    for s in report.summaries:
        lat = f"{_fmt(s.latency.mean_ms)} / {_fmt(s.latency.median_ms)} / {_fmt(s.latency.p95_ms)} ms"
        cost_str = (
            f"${s.cost.mean_cost_per_request_usd}"
            if s.cost.mean_cost_per_request_usd is not None
            else "N/A"
        )
        lines.append(
            f"| `{s.provider_id}` | `{s.model}` | `{s.privacy_tier}` "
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

    lines.extend(["", "## Trade-Off Analysis (No Automatic Winner)", ""])
    rec = report.recommendations
    lines.append(f"- **Evidence sufficient for selection:** `{rec.get('evidence_sufficient', False)}`")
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

    return {
        "baseline_generated_at": baseline_data.get("generated_at"),
        "candidate_generated_at": candidate_data.get("generated_at"),
        "baseline_mode": baseline_data.get("mode"),
        "candidate_mode": candidate_data.get("mode"),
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
