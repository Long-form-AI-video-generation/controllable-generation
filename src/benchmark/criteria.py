"""Acceptance criteria: declared thresholds checked against aggregates.

Thresholds are read from a ``benchmark-criteria-v1`` file.  This module chooses
no threshold itself.  A criterion that cannot be evaluated (too few videos, or
no such measurement) is reported as ``not_evaluated`` and never as a pass.
"""

from __future__ import annotations

import operator
import os
from typing import Any, Callable, Mapping

from .metrics import (
    METRIC_REGISTRY,
    BenchmarkInputError,
    metric_specs,
    read_json_bytes,
    require_number,
)


CRITERIA_SCHEMA_VERSION = "benchmark-criteria-v1"
CRITERIA_FILE_KEYS = frozenset({"schema_version", "criteria"})
CRITERION_KEYS = frozenset(
    {"id", "control", "metric", "statistic", "op", "threshold", "min_videos"}
)

PASS = "pass"
FAIL = "fail"
NOT_EVALUATED = "not_evaluated"

OPERATORS: Mapping[str, Callable[[float, float], bool]] = {
    ">": operator.gt,
    ">=": operator.ge,
    "<": operator.lt,
    "<=": operator.le,
}

# statistic name -> (section of the metric aggregate, field in that section).
# The section's "videos" count is compared with the criterion's min_videos.
STATISTICS: Mapping[str, tuple[str, str]] = {
    "controlled_mean": ("controlled", "mean"),
    "base_mean": ("base", "mean"),
    "delta_mean": ("delta", "mean"),
    "delta_ci_low": ("delta", "ci_low"),
    "delta_ci_high": ("delta", "ci_high"),
    "win_rate": ("delta", "win_rate"),
    "seed_std_mean": ("seed_spread", "mean_std"),
}


def require_exact_keys(value: Any, keys: frozenset[str], path: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise BenchmarkInputError(f"{path}: must be an object, got {type(value).__name__}")
    missing = sorted(keys.difference(value))
    unknown = sorted(set(value).difference(keys))
    if missing:
        raise BenchmarkInputError(f"{path}: missing required fields {missing}")
    if unknown:
        raise BenchmarkInputError(f"{path}: unknown fields {unknown}")
    return value


def require_nonempty_str(value: Any, path: str) -> str:
    if not isinstance(value, str) or not value:
        raise BenchmarkInputError(f"{path}: must be a nonempty string")
    return value


def validate_criteria(document: Any) -> list[dict[str, Any]]:
    """Validate a parsed criteria file and return its criteria."""

    document = require_exact_keys(document, CRITERIA_FILE_KEYS, "criteria file")
    if document["schema_version"] != CRITERIA_SCHEMA_VERSION:
        raise BenchmarkInputError(
            f"schema_version: must be exactly {CRITERIA_SCHEMA_VERSION!r}"
        )
    criteria = document["criteria"]
    if not isinstance(criteria, list) or not criteria:
        raise BenchmarkInputError("criteria: must be a nonempty array")

    seen: set[str] = set()
    for index, criterion in enumerate(criteria):
        path = f"criteria[{index}]"
        require_exact_keys(criterion, CRITERION_KEYS, path)
        identifier = require_nonempty_str(criterion["id"], f"{path}.id")
        if identifier in seen:
            raise BenchmarkInputError(f"{path}.id: duplicate criterion id {identifier!r}")
        seen.add(identifier)

        control = criterion["control"]
        if not isinstance(control, str) or control not in METRIC_REGISTRY:
            raise BenchmarkInputError(
                f"{path}.control: must be one of {sorted(METRIC_REGISTRY)}, got {control!r}"
            )
        names = [spec.name for spec in metric_specs(control)]
        if criterion["metric"] not in names:
            raise BenchmarkInputError(
                f"{path}.metric: must be one of {names} for control {control!r}"
            )
        if criterion["statistic"] not in STATISTICS:
            raise BenchmarkInputError(
                f"{path}.statistic: must be one of {sorted(STATISTICS)}"
            )
        if criterion["op"] not in OPERATORS:
            raise BenchmarkInputError(f"{path}.op: must be one of {sorted(OPERATORS)}")
        require_number(criterion["threshold"], f"{path}.threshold")
        minimum = criterion["min_videos"]
        if type(minimum) is not int or minimum < 1:
            raise BenchmarkInputError(f"{path}.min_videos: must be a positive integer")
    return criteria


def load_criteria(path: str | os.PathLike[str]) -> tuple[list[dict[str, Any]], bytes]:
    """Read and validate a criteria file; return ``(criteria, raw_bytes)``."""

    document, raw = read_json_bytes(path)
    try:
        return validate_criteria(document), raw
    except BenchmarkInputError as error:
        raise BenchmarkInputError(f"{os.fspath(path)}: {error}") from error


def evaluate_criterion(
    criterion: Mapping[str, Any],
    controls: Mapping[str, Mapping[str, Any]],
) -> dict[str, Any]:
    """Check one criterion against the aggregated controls."""

    result = dict(criterion)
    section_name, field = STATISTICS[criterion["statistic"]]
    control = controls.get(criterion["control"])
    section = None if control is None else control["metrics"][criterion["metric"]][section_name]
    value = None if section is None else section[field]
    videos = 0 if section is None else section["videos"]
    result["value"] = value
    result["videos"] = videos

    if control is None:
        result["status"] = NOT_EVALUATED
        result["reason"] = f"the manifest has no runs for control {criterion['control']!r}"
    elif value is None:
        result["status"] = NOT_EVALUATED
        result["reason"] = f"{criterion['statistic']} is not available for this metric"
    elif videos < criterion["min_videos"]:
        result["status"] = NOT_EVALUATED
        result["reason"] = f"{videos} videos measured; {criterion['min_videos']} required"
    else:
        passed = OPERATORS[criterion["op"]](value, criterion["threshold"])
        result["status"] = PASS if passed else FAIL
        result["reason"] = None
    return result


def evaluate_criteria(
    criteria: list[dict[str, Any]],
    controls: Mapping[str, Mapping[str, Any]],
) -> list[dict[str, Any]]:
    return [evaluate_criterion(criterion, controls) for criterion in criteria]


def overall_status(results: list[dict[str, Any]]) -> str:
    """``pass`` only if every criterion passed; ``fail`` if any failed."""

    statuses = {result["status"] for result in results}
    if FAIL in statuses:
        return FAIL
    if NOT_EVALUATED in statuses:
        return "incomplete"
    return PASS
