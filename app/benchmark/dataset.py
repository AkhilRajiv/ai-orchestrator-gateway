"""Reproducible benchmark dataset loader and validator (Phase 3.5)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from app.benchmark.models import BenchmarkCase, VALID_CATEGORIES
from app.nlp import detect_and_mask_pii

DEFAULT_DATASET_PATH = Path(__file__).resolve().parent / "datasets" / "default_60.json"


def load_dataset(
    path: str | Path | None = None,
    *,
    categories: set[str] | frozenset[str] | None = None,
    difficulties: set[str] | frozenset[str] | None = None,
    limit: int | None = None,
    per_category_limit: int | None = None,
    check_pii: bool = True,
) -> tuple[list[BenchmarkCase], dict[str, Any]]:
    """Loads, validates, and optionally filters a benchmark JSON dataset.

    Returns ``(cases, dataset_metadata)``.
    Raises ``ValueError`` on duplicate IDs, unknown categories, or undeclared PII.
    """
    dataset_file = Path(path) if path is not None else DEFAULT_DATASET_PATH
    raw = json.loads(dataset_file.read_text(encoding="utf-8"))
    if not isinstance(raw, dict) or "cases" not in raw or not isinstance(raw["cases"], list):
        raise ValueError("Benchmark dataset must be a JSON object with a 'cases' list.")

    seen_ids: set[str] = set()
    all_cases: list[BenchmarkCase] = []
    for idx, entry in enumerate(raw["cases"]):
        case = BenchmarkCase.model_validate(entry)
        if case.case_id in seen_ids:
            raise ValueError(f"Duplicate benchmark case_id '{case.case_id}' at index {idx}.")
        if case.category not in VALID_CATEGORIES:
            raise ValueError(f"Invalid category '{case.category}' for case '{case.case_id}'.")
        seen_ids.add(case.case_id)

        if check_pii and not case.contains_pii:
            for msg in case.messages:
                _masked, pii_types = detect_and_mask_pii(msg.content)
                if pii_types:
                    raise ValueError(
                        f"Case '{case.case_id}' contains undeclared PII types {pii_types}."
                    )
        all_cases.append(case)

    filtered = all_cases
    if categories:
        allowed_cats = {c.strip().lower() for c in categories if c.strip()}
        filtered = [c for c in filtered if c.category in allowed_cats]
    if difficulties:
        allowed_diffs = {d.strip().lower() for d in difficulties if d.strip()}
        filtered = [c for c in filtered if c.difficulty in allowed_diffs]
    if per_category_limit is not None:
        if per_category_limit < 1:
            raise ValueError("per_category_limit must be >= 1.")
        per_cat_counts: dict[str, int] = {}
        sampled: list[BenchmarkCase] = []
        for c in filtered:
            seen = per_cat_counts.get(c.category, 0)
            if seen < per_category_limit:
                sampled.append(c)
                per_cat_counts[c.category] = seen + 1
        filtered = sampled
    if limit is not None:
        if limit < 1:
            raise ValueError("limit must be >= 1.")
        filtered = filtered[:limit]

    counts_by_cat: dict[str, int] = {}
    counts_by_diff: dict[str, int] = {}
    for c in filtered:
        counts_by_cat[c.category] = counts_by_cat.get(c.category, 0) + 1
        counts_by_diff[c.difficulty] = counts_by_diff.get(c.difficulty, 0) + 1

    meta = {
        "dataset_name": str(raw.get("name", dataset_file.stem)),
        "dataset_version": str(raw.get("version", "1.0")),
        "source_file": dataset_file.name,
        "total_in_file": len(all_cases),
        "selected_count": len(filtered),
        "counts_by_category": dict(sorted(counts_by_cat.items())),
        "counts_by_difficulty": dict(sorted(counts_by_diff.items())),
    }
    return filtered, meta
