"""Provider-independent LLM benchmarking & evaluation framework (Phase 3.5).

Independent of the production chat request lifecycle.
Default mode is deterministic offline execution using MockProvider (zero network calls).
"""

from app.benchmark.dataset import DEFAULT_DATASET_PATH, load_dataset
from app.benchmark.evaluator import evaluate_response
from app.benchmark.models import (
    BenchmarkCase,
    BenchmarkReport,
    BenchmarkRunConfig,
    CaseResult,
    CheckResult,
    CostStats,
    EvaluationCriteria,
    JsonValidationSpec,
    LatencyStats,
    ProviderSummary,
    ProviderTargetConfig,
    QualityStats,
    TokenStats,
)
from app.benchmark.presets import (
    build_default_provider_presets,
    build_local_qwen_registry,
    build_local_qwen_target,
    build_offline_mock_registry,
    load_targets_from_json,
    try_load_local_qwen_engine,
)
from app.benchmark.report import (
    compare_reports,
    render_json_report,
    render_markdown_report,
    write_report_files,
)
from app.benchmark.runner import run_benchmark
from app.benchmark.stats import (
    aggregate_provider_results,
    build_tradeoff_recommendations,
    compute_percentile,
    summarize_latencies,
)

__all__ = [
    "BenchmarkCase",
    "BenchmarkReport",
    "BenchmarkRunConfig",
    "CaseResult",
    "CheckResult",
    "CostStats",
    "DEFAULT_DATASET_PATH",
    "EvaluationCriteria",
    "JsonValidationSpec",
    "LatencyStats",
    "ProviderSummary",
    "ProviderTargetConfig",
    "QualityStats",
    "TokenStats",
    "aggregate_provider_results",
    "build_default_provider_presets",
    "build_local_qwen_registry",
    "build_local_qwen_target",
    "build_offline_mock_registry",
    "build_tradeoff_recommendations",
    "compare_reports",
    "compute_percentile",
    "evaluate_response",
    "load_dataset",
    "load_targets_from_json",
    "render_json_report",
    "render_markdown_report",
    "run_benchmark",
    "summarize_latencies",
    "try_load_local_qwen_engine",
    "write_report_files",
]
