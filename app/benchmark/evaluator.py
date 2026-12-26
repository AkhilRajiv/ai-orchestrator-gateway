"""Deterministic benchmark response evaluator (Phase 3.5).

Reuses ``app.guardrail.OutputGuardrail`` for markdown-fence stripping and JSON parsing.
Never uses subjective LLM-as-judge calls as the primary evaluation mechanism.
"""

from __future__ import annotations

import ast
import json
import math
import re
from typing import Any

from app.benchmark.models import BenchmarkCase, CheckResult, JsonValidationSpec
from app.guardrail import OutputGuardrail


def _reject_json_constant(token: str) -> Any:
    raise ValueError(f"Non-standard JSON constant rejected: {token}")


def _matches_type(value: Any, expected_type: str) -> bool:
    if expected_type == "bool":
        return isinstance(value, bool)
    if expected_type == "int":
        return isinstance(value, int) and not isinstance(value, bool)
    if expected_type == "float":
        return (
            isinstance(value, (int, float))
            and not isinstance(value, bool)
            and math.isfinite(value)
        )
    if expected_type == "str":
        return isinstance(value, str)
    if expected_type == "list":
        return isinstance(value, list)
    if expected_type == "dict":
        return isinstance(value, dict)
    return False


def _extract_python_code(raw_text: str) -> str:
    text = (raw_text or "").strip()
    match = re.search(r"```(?:python|py)?\s*\n(.*?)```", text, re.DOTALL | re.IGNORECASE)
    if match:
        return match.group(1).strip()
    return OutputGuardrail.strip_markdown_fences(text)


def _check_json_spec(parsed: dict[str, Any], spec: JsonValidationSpec) -> list[CheckResult]:
    checks: list[CheckResult] = []
    missing = [k for k in spec.required_keys if k not in parsed]
    checks.append(
        CheckResult(
            name="json_required_keys",
            passed=not missing,
            detail="all required keys present" if not missing else f"missing={missing}",
        )
    )
    for key, type_name in spec.field_types.items():
        if key not in parsed:
            checks.append(
                CheckResult(
                    name=f"json_type:{key}",
                    passed=False,
                    detail=f"missing key '{key}'",
                )
            )
        else:
            ok = _matches_type(parsed[key], type_name)
            checks.append(
                CheckResult(
                    name=f"json_type:{key}",
                    passed=ok,
                    detail=f"expected {type_name}" if not ok else "ok",
                )
            )
    for key, allowed in spec.enum_values.items():
        ok = key in parsed and parsed[key] in allowed
        checks.append(
            CheckResult(
                name=f"json_enum:{key}",
                passed=ok,
                detail=f"expected one of {list(allowed)}" if not ok else "ok",
            )
        )
    for key, expected in spec.exact_values.items():
        val = parsed.get(key)
        # Avoid True == 1 false positives
        ok = (
            key in parsed
            and type(val) is type(expected)
            and val == expected
        )
        checks.append(
            CheckResult(
                name=f"json_exact:{key}",
                passed=ok,
                detail=f"expected {expected!r}" if not ok else "ok",
            )
        )
    if spec.no_extra_keys:
        allowed_keys = (
            set(spec.required_keys)
            | set(spec.field_types)
            | set(spec.enum_values)
            | set(spec.exact_values)
        )
        extras = sorted(k for k in parsed if k not in allowed_keys)
        checks.append(
            CheckResult(
                name="json_no_extra_keys",
                passed=not extras,
                detail="ok" if not extras else f"unexpected={extras}",
            )
        )
    return checks


def evaluate_response(
    case: BenchmarkCase,
    content: str,
) -> tuple[bool, bool | None, list[CheckResult]]:
    """Evaluates a provider output deterministically against ``case.criteria``.

    Returns ``(is_correct, json_valid_or_none, check_results)``.
    ``json_valid`` is ``None`` when the case does not request structured JSON output.
    """
    raw = content or ""
    criteria = case.criteria
    checks: list[CheckResult] = []

    non_empty = bool(raw.strip())
    checks.append(CheckResult("non_empty", non_empty, "" if non_empty else "empty response"))

    if criteria.forbid_markdown_fences:
        has_fence = "```" in raw
        checks.append(
            CheckResult(
                "no_markdown_fences",
                not has_fence,
                "markdown fence detected" if has_fence else "ok",
            )
        )

    json_expected = bool(
        case.response_format_type in ("json_object", "json_schema")
        or criteria.must_parse_json_only
        or criteria.json_spec is not None
    )
    json_valid: bool | None = None
    parsed_obj: dict[str, Any] | None = None
    if json_expected:
        if criteria.must_parse_json_only:
            # Strict mode: no surrounding prose, markdown fences, or NaN/Infinity constants.
            try:
                loaded = json.loads(raw.strip(), parse_constant=_reject_json_constant)
                ok = isinstance(loaded, dict)
                parsed_obj = loaded if ok else None
            except Exception:
                ok = False
        else:
            ok, parsed_obj = OutputGuardrail.parse_json_object(raw)
        json_valid = ok
        checks.append(CheckResult("json_valid", ok, "ok" if ok else "invalid JSON object"))
        if ok and parsed_obj is not None and criteria.json_spec is not None:
            checks.extend(_check_json_spec(parsed_obj, criteria.json_spec))
        elif not ok and criteria.json_spec is not None:
            checks.append(CheckResult("json_spec", False, "skipped due to invalid JSON"))

    haystack = raw if criteria.case_sensitive else raw.lower()
    for term in criteria.must_contain_all:
        needle = term if criteria.case_sensitive else term.lower()
        found = needle in haystack
        checks.append(
            CheckResult(
                f"contains:{term}",
                found,
                "ok" if found else f"missing substring '{term}'",
            )
        )

    if criteria.must_contain_any:
        matched = any(
            (term if criteria.case_sensitive else term.lower()) in haystack
            for term in criteria.must_contain_any
        )
        checks.append(
            CheckResult(
                "contains_any",
                matched,
                "ok" if matched else f"none of {list(criteria.must_contain_any)} found",
            )
        )

    for term in criteria.must_not_contain:
        needle = term if criteria.case_sensitive else term.lower()
        absent = needle not in haystack
        checks.append(
            CheckResult(
                f"forbids:{term}",
                absent,
                "ok" if absent else f"forbidden substring '{term}' present",
            )
        )

    flags = 0 if criteria.case_sensitive else re.IGNORECASE
    for pattern in criteria.regex_patterns:
        try:
            matched = bool(re.search(pattern, raw, flags))
            detail = "ok" if matched else "regex did not match"
        except re.error:
            matched = False
            detail = "invalid regex pattern"
        checks.append(
            CheckResult(
                f"regex:{pattern[:32]}",
                matched,
                detail,
            )
        )

    words = raw.split()
    if criteria.max_words is not None:
        ok = len(words) <= criteria.max_words
        checks.append(
            CheckResult("max_words", ok, f"{len(words)} <= {criteria.max_words}")
        )
    if criteria.min_words is not None:
        ok = len(words) >= criteria.min_words
        checks.append(
            CheckResult("min_words", ok, f"{len(words)} >= {criteria.min_words}")
        )

    lines = [ln for ln in raw.splitlines() if ln.strip()]
    if criteria.max_lines is not None:
        ok = len(lines) <= criteria.max_lines
        checks.append(
            CheckResult("max_lines", ok, f"{len(lines)} <= {criteria.max_lines}")
        )
    if criteria.exact_line_count is not None:
        ok = len(lines) == criteria.exact_line_count
        checks.append(
            CheckResult(
                "exact_line_count",
                ok,
                f"{len(lines)} == {criteria.exact_line_count}",
            )
        )

    if criteria.must_be_valid_python or criteria.required_python_defs:
        code = _extract_python_code(raw)
        parsed_ast: ast.Module | None = None
        try:
            parsed_ast = ast.parse(code)
            py_ok = bool(code.strip())
            detail = "ok" if py_ok else "empty code"
        except SyntaxError as exc:
            py_ok = False
            detail = f"SyntaxError line {exc.lineno}"
        checks.append(CheckResult("valid_python", py_ok, detail))
        if criteria.required_python_defs:
            defined_names = (
                {
                    node.name
                    for node in ast.walk(parsed_ast)
                    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
                }
                if parsed_ast is not None
                else set()
            )
            missing_defs = [name for name in criteria.required_python_defs if name not in defined_names]
            checks.append(
                CheckResult(
                    "python_required_defs",
                    bool(parsed_ast is not None and not missing_defs),
                    "ok" if (parsed_ast is not None and not missing_defs) else f"missing={missing_defs}",
                )
            )

    is_correct = all(c.passed for c in checks)
    return is_correct, json_valid, checks
