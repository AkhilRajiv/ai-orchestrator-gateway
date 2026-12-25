"""CLI entry point for multi-provider benchmarking (Phase 3.5).

Offline mode (MockProvider, zero network, zero credentials) is the default.
Live mode is strictly disabled unless BOTH ``--mode live`` AND ``--confirm-live`` are supplied.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path

from app.benchmark.dataset import load_dataset
from app.benchmark.models import BenchmarkRunConfig, ProviderTargetConfig
from app.benchmark.presets import (
    build_default_provider_presets,
    build_offline_mock_registry,
    load_targets_from_json,
)
from app.benchmark.report import (
    compare_reports,
    render_markdown_report,
    write_report_files,
)
from app.benchmark.runner import run_benchmark
from app.providers.openai_compat import OpenAICompatibleAdapter
from app.providers.pricing import PricingTable
from app.providers.registry import ProviderRegistry
from app.providers.security import resolve_secret_from_env


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Universal AI Response Orchestrator — Provider Benchmark CLI"
    )
    parser.add_argument(
        "--mode",
        choices=("offline", "live"),
        default="offline",
        help="Execution mode (default: offline using deterministic MockProvider).",
    )
    parser.add_argument(
        "--confirm-live",
        action="store_true",
        help="Required explicit confirmation before making any live provider HTTP requests.",
    )
    parser.add_argument(
        "--dataset",
        default=None,
        help="Optional path to custom benchmark dataset JSON (defaults to built-in 60-case suite).",
    )
    parser.add_argument(
        "--categories",
        default="",
        help="Comma-separated category filter.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional maximum number of cases to run per provider.",
    )
    parser.add_argument(
        "--providers",
        default="",
        help="Comma-separated preset names for live mode (e.g. groq,gemini,openrouter).",
    )
    parser.add_argument(
        "--targets",
        default=None,
        help="Optional JSON file defining custom OpenAI-compatible benchmark targets.",
    )
    parser.add_argument(
        "--no-stream",
        action="store_true",
        help="Disable streaming (skip TTFT measurement).",
    )
    parser.add_argument(
        "--concurrency",
        type=int,
        default=1,
        help="Max concurrent requests per provider (1-16, default: 1).",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=30.0,
        help="Per-request timeout in seconds (default: 30).",
    )
    parser.add_argument(
        "--delay",
        type=float,
        default=0.0,
        help="Optional delay between requests in seconds (rate-limit politeness).",
    )
    parser.add_argument(
        "--zdr-approved",
        default="",
        help="Comma-separated provider IDs explicitly approved for PII when zdr_verified.",
    )
    parser.add_argument(
        "--output-dir",
        default=None,
        help="Directory to write benchmark JSON and Markdown reports.",
    )
    parser.add_argument(
        "--prefix",
        default="benchmark",
        help="Filename prefix for written report files.",
    )
    parser.add_argument(
        "--compare",
        nargs=2,
        metavar=("BASELINE_JSON", "CANDIDATE_JSON"),
        default=None,
        help="Compare two previously generated JSON benchmark reports and exit.",
    )
    return parser.parse_args(argv)


def _build_live_registry(
    targets: list[ProviderTargetConfig],
    config: BenchmarkRunConfig,
) -> tuple[ProviderRegistry, list[ProviderTargetConfig], PricingTable]:
    registry = ProviderRegistry()
    pricing = PricingTable()
    ready_targets: list[ProviderTargetConfig] = []

    for target in targets:
        if target.adapter_type != "openai_compat" or not target.base_url:
            continue
        if target.model.startswith("SET_ACTIVE_"):
            raise ValueError(
                f"Target '{target.provider_id}' requires an active model ID before live benchmarking."
            )
        api_key = resolve_secret_from_env(target.secret_env_ref)
        if target.secret_env_ref and not api_key:
            continue
        if target.pricing is not None:
            pricing.register(target.provider_id, target.model, target.pricing)
        adapter = OpenAICompatibleAdapter(
            provider_id=target.provider_id,
            base_url=target.base_url,
            api_key=api_key,
            models={target.model: target.capabilities},
            pricing_table=pricing,
            extra_headers=target.extra_headers,
            read_timeout=config.timeout_seconds,
            max_retries=config.max_retries,
        )
        registry.register(adapter)
        ready_targets.append(target)

    return registry, ready_targets, pricing


async def _async_main(args: argparse.Namespace) -> int:
    if args.mode == "live" and not args.confirm_live:
        print(
            "REFUSED: Live benchmarking is disabled by default. "
            "Pass --confirm-live to explicitly authorize outbound requests.",
            file=sys.stderr,
        )
        return 2

    cats = {c.strip() for c in args.categories.split(",") if c.strip()} or None
    cases, ds_meta = load_dataset(args.dataset, categories=cats, limit=args.limit)
    zdr_approved = tuple(p.strip().lower() for p in args.zdr_approved.split(",") if p.strip())

    config = BenchmarkRunConfig(
        mode=args.mode,
        stream=not args.no_stream,
        concurrency=args.concurrency,
        max_requests_per_provider=max(1, len(cases)),
        timeout_seconds=args.timeout,
        delay_between_requests_seconds=args.delay,
        allow_pii_prompts=False,
        zdr_approved_providers=zdr_approved,
        dataset_version=ds_meta["dataset_version"],
        dataset_path=ds_meta["source_file"],
    )

    if args.mode == "offline":
        registry, targets, pricing = build_offline_mock_registry(cases)
    else:
        if args.targets:
            selected = load_targets_from_json(args.targets)
        else:
            presets = build_default_provider_presets()
            wanted = [p.strip().lower() for p in args.providers.split(",") if p.strip()]
            if not wanted:
                print(
                    "ERROR: Live mode requires --providers or --targets.",
                    file=sys.stderr,
                )
                return 2
            unknown = [p for p in wanted if p not in presets]
            if unknown:
                print(f"ERROR: Unknown provider preset(s): {unknown}", file=sys.stderr)
                return 2
            selected = [presets[p] for p in wanted]
        registry, targets, pricing = _build_live_registry(selected, config)

    try:
        report = await run_benchmark(
            registry,
            targets,
            cases,
            config,
            pricing_table=pricing,
            dataset_metadata=ds_meta,
            live_confirmed=(args.mode == "live" and args.confirm_live),
        )
    finally:
        await registry.close_all()

    if args.output_dir:
        json_path, md_path = write_report_files(report, args.output_dir, prefix=args.prefix)
        print(f"Wrote reports: {json_path} and {md_path}")

    print(render_markdown_report(report))
    return 0


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    if args.compare:
        base_data = json.loads(Path(args.compare[0]).read_text(encoding="utf-8"))
        cand_data = json.loads(Path(args.compare[1]).read_text(encoding="utf-8"))
        print(json.dumps(compare_reports(base_data, cand_data), indent=2, sort_keys=True))
        return 0
    return asyncio.run(_async_main(args))


if __name__ == "__main__":
    raise SystemExit(main())
