"""Typed data models for the Phase 3.5 multi-provider benchmark framework."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from decimal import Decimal
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from app.providers.base import ChatMessage, ProviderCapabilities, ResponseFormatType
from app.providers.pricing import ModelPricing

BenchmarkCategory = Literal[
    "general_reasoning",
    "coding_debugging",
    "structured_json",
    "summarization",
    "instruction_following",
    "multi_turn_context",
]

DifficultyLevel = Literal["easy", "medium", "hard"]

VALID_CATEGORIES: frozenset[str] = frozenset({
    "general_reasoning",
    "coding_debugging",
    "structured_json",
    "summarization",
    "instruction_following",
    "multi_turn_context",
})


class JsonValidationSpec(BaseModel):
    """Deterministic checks applied to parsed JSON object responses."""

    model_config = ConfigDict(frozen=True)

    required_keys: tuple[str, ...] = ()
    field_types: dict[str, Literal["str", "int", "float", "bool", "list", "dict"]] = Field(
        default_factory=dict
    )
    enum_values: dict[str, tuple[Any, ...]] = Field(default_factory=dict)
    exact_values: dict[str, Any] = Field(default_factory=dict)
    no_extra_keys: bool = False


class EvaluationCriteria(BaseModel):
    """Deterministic pass/fail evaluation criteria for a benchmark prompt."""

    model_config = ConfigDict(frozen=True)

    must_contain_all: tuple[str, ...] = ()
    must_contain_any: tuple[str, ...] = ()
    must_not_contain: tuple[str, ...] = ()
    regex_patterns: tuple[str, ...] = ()
    case_sensitive: bool = False
    max_words: int | None = Field(default=None, ge=1)
    min_words: int | None = Field(default=None, ge=1)
    max_lines: int | None = Field(default=None, ge=1)
    exact_line_count: int | None = Field(default=None, ge=1)
    forbid_markdown_fences: bool = False
    must_parse_json_only: bool = False
    json_spec: JsonValidationSpec | None = None
    must_be_valid_python: bool = False
    required_python_defs: tuple[str, ...] = ()


class BenchmarkCase(BaseModel):
    """Single reproducible benchmark test case."""

    model_config = ConfigDict(frozen=True)

    case_id: str = Field(..., min_length=1, max_length=64, pattern=r"^[a-z0-9][a-z0-9_-]*$")
    category: BenchmarkCategory
    difficulty: DifficultyLevel
    messages: tuple[ChatMessage, ...] = Field(..., min_length=1)
    expected_behavior: str = Field(..., min_length=1, max_length=400)
    criteria: EvaluationCriteria = Field(default_factory=EvaluationCriteria)
    response_format_type: ResponseFormatType = "text"
    json_schema: dict[str, Any] | None = None
    max_tokens: int = Field(default=512, ge=16, le=8192)
    temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    contains_pii: bool = False
    tags: tuple[str, ...] = ()


@dataclass(frozen=True)
class ProviderTargetConfig:
    """Declarative target configuration for benchmarking a provider + model pair.

    Never holds plaintext credentials; live mode resolves ``secret_env_ref``
    strictly through ``app.providers.security.resolve_secret_from_env``.
    """

    provider_id: str
    model: str
    adapter_type: Literal["openai_compat", "mock", "local_inprocess"] = "openai_compat"
    base_url: str | None = None
    secret_env_ref: str | None = None
    capabilities: ProviderCapabilities = field(default_factory=ProviderCapabilities)
    pricing: ModelPricing | None = None
    extra_headers: dict[str, str] = field(default_factory=dict)
    display_name: str = ""
    notes: str = ""
    live_benchmark_enabled: bool = False
    zero_cost_verified: bool = False
    free_tier_notes: str = ""
    allow_cloud_fallback: bool = False

    def __repr__(self) -> str:
        return (
            f"ProviderTargetConfig(provider_id={self.provider_id!r}, model={self.model!r}, "
            f"adapter_type={self.adapter_type!r}, base_url={self.base_url!r}, "
            f"secret_env_ref={self.secret_env_ref!r}, privacy_tier={self.capabilities.privacy_tier!r}, "
            f"live_benchmark_enabled={self.live_benchmark_enabled!r}, "
            f"zero_cost_verified={self.zero_cost_verified!r})"
        )


@dataclass(frozen=True)
class BenchmarkRunConfig:
    """Execution parameters governing safety, concurrency, and reproducibility."""

    mode: Literal["offline", "local", "live"] = "offline"
    stream: bool = True
    concurrency: int = 1
    max_requests_per_provider: int = 60
    timeout_seconds: float = 30.0
    max_retries: int = 0
    delay_between_requests_seconds: float = 0.0
    allow_pii_prompts: bool = False
    allow_external_fallback: bool = False
    zero_cost_policy: bool = True
    zdr_approved_providers: tuple[str, ...] = ()
    dataset_version: str = "1.0"
    dataset_path: str = ""

    def __post_init__(self) -> None:
        if self.concurrency < 1 or self.concurrency > 16:
            raise ValueError("concurrency must be between 1 and 16.")
        if self.max_requests_per_provider < 1 or self.max_requests_per_provider > 500:
            raise ValueError("max_requests_per_provider must be between 1 and 500.")
        if self.timeout_seconds <= 0.0 or self.timeout_seconds > 300.0:
            raise ValueError("timeout_seconds must be in (0, 300].")
        if self.max_retries < 0 or self.max_retries > 2:
            raise ValueError("max_retries must be between 0 and 2.")
        if self.mode == "live" and self.max_retries != 0:
            raise ValueError(
                "max_retries must be 0 in live benchmark mode (zero-cost safeguard)."
            )
        if self.mode in ("offline", "local") and self.allow_external_fallback:
            raise ValueError(
                "allow_external_fallback must be False in offline and local benchmark modes."
            )
        if self.delay_between_requests_seconds < 0.0:
            raise ValueError("delay_between_requests_seconds must be >= 0.")


@dataclass(frozen=True)
class CheckResult:
    name: str
    passed: bool
    detail: str = ""


@dataclass(frozen=True)
class CaseResult:
    """Normalized outcome for one (provider, model, case) execution.

    Missing measurements are explicitly ``None`` — never fabricated as zero.
    Raw prompts and secrets are never persisted here.
    """

    provider_id: str
    model: str
    case_id: str
    category: str
    difficulty: str
    status: Literal["success", "error", "skipped"]
    error_code: str | None = None
    error_detail: str | None = None
    skipped_reason: str | None = None
    streamed: bool = False
    ttft_ms: float | None = None
    total_latency_ms: float | None = None
    tokens_per_second: float | None = None
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    cached_tokens: int | None = None
    total_tokens: int | None = None
    usage_source: Literal["reported", "estimated", "missing"] = "missing"
    estimated_cost_usd: str | None = None  # Decimal string when pricing known, else None
    json_valid: bool | None = None
    correct: bool | None = None
    checks: tuple[CheckResult, ...] = ()
    finish_reason: str | None = None
    output_char_len: int | None = None


@dataclass(frozen=True)
class LatencyStats:
    count: int
    mean_ms: float | None
    median_ms: float | None
    p95_ms: float | None
    min_ms: float | None
    max_ms: float | None


@dataclass(frozen=True)
class TokenStats:
    reported_usage_count: int
    estimated_usage_count: int
    missing_usage_count: int
    total_prompt_tokens: int | None
    total_completion_tokens: int | None
    total_cached_tokens: int | None
    mean_prompt_tokens: float | None
    mean_completion_tokens: float | None


@dataclass(frozen=True)
class QualityStats:
    evaluated_count: int
    correct_count: int
    correctness_rate: float | None
    json_applicable_count: int
    json_valid_count: int
    json_validity_rate: float | None
    by_category: dict[str, dict[str, Any]]


@dataclass(frozen=True)
class CostStats:
    priced_request_count: int
    unpriced_request_count: int
    total_estimated_cost_usd: str | None  # Decimal string when priced_request_count > 0
    mean_cost_per_request_usd: str | None
    currency: str = "USD"


@dataclass(frozen=True)
class ProviderSummary:
    provider_id: str
    model: str
    display_name: str
    privacy_tier: str
    total_requests: int
    successful_requests: int
    failed_requests: int
    skipped_requests: int
    success_rate: float | None
    timeout_count: int
    timeout_rate: float | None
    rate_limit_count: int
    rate_limit_rate: float | None
    error_counts: dict[str, int]
    latency: LatencyStats
    ttft: LatencyStats
    tokens_per_second_mean: float | None
    tokens_per_second_median: float | None
    tokens: TokenStats
    quality: QualityStats
    cost: CostStats
    declared_capabilities: dict[str, Any]
    missing_capabilities: tuple[str, ...]
    notes: str = ""
    result_kind: Literal["mock_fixture", "local_model", "live_provider"] = "mock_fixture"
    is_mock: bool = False


@dataclass(frozen=True)
class BenchmarkReport:
    schema_version: str
    generated_at: str
    mode: Literal["offline", "local", "live"]
    environment: dict[str, Any]
    config: dict[str, Any]
    dataset_summary: dict[str, Any]
    summaries: tuple[ProviderSummary, ...]
    recommendations: dict[str, Any]
    results: tuple[CaseResult, ...]
    contains_mock_results: bool = False
    mock_only: bool = False
    warnings: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def decimal_to_str(value: Decimal | None) -> str | None:
    if value is None:
        return None
    return format(value, "f")
