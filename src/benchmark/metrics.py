"""Metric definitions for per-video evaluation reports.

Each control's evaluator (``src/sketch_models/evaluate.py``,
``src/mask_models/evaluate.py``) writes one JSON report per
reference/base/controlled video triple.  This module names the values the
benchmark reads from those reports and extracts them strictly: a missing key or
a non-numeric value is an error, while an explicit ``null`` is a missing
measurement.

Only the standard library is used, so reports can be checked without NumPy,
OpenCV or model weights.
"""

from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass
from typing import Any, Mapping


HIGHER_IS_BETTER = "higher"
LOWER_IS_BETTER = "lower"
NO_DIRECTION = "none"

RUNTIME_METRIC = "runtime_seconds"


class BenchmarkInputError(ValueError):
    """Raised when a benchmark input file is unreadable or malformed."""


@dataclass(frozen=True)
class MetricSpec:
    """Where one metric lives in an evaluator report and how to read it.

    ``base_path`` is ``None`` when the report has no matched base-WAN value.
    ``direction`` is ``"none"`` for descriptive values where neither a higher
    nor a lower number is an improvement.  ``after_first_frame`` marks values
    measured on frames 1 onward; a one-frame clip has no such measurement.
    """

    name: str
    controlled_path: tuple[str, ...]
    base_path: tuple[str, ...] | None
    direction: str
    after_first_frame: bool = False

    def __post_init__(self) -> None:
        if self.direction not in (HIGHER_IS_BETTER, LOWER_IS_BETTER, NO_DIRECTION):
            raise ValueError(f"unknown direction {self.direction!r}")
        if not self.name or not self.controlled_path:
            raise ValueError("metric name and controlled_path must be non-empty")


_VIDEO_HEALTH = (
    MetricSpec(
        "temporal_mad",
        ("video_health", "controlled", "temporal_mad"),
        ("video_health", "base", "temporal_mad"),
        NO_DIRECTION,
    ),
    MetricSpec(
        "control_effect_mad",
        ("base_controlled_pixel_mad", "frames_1_plus"),
        None,
        NO_DIRECTION,
        after_first_frame=True,
    ),
)

# Frame 0 is the reference image, and both evaluators report it separately, so
# adherence is read from frames 1 onward.  The mask evaluator fills its
# ``frames_1_plus`` section with frame-0 numbers for a one-frame clip, which is
# why ``after_first_frame`` values are never read from one-frame reports.
METRIC_REGISTRY: Mapping[str, tuple[MetricSpec, ...]] = {
    "canny": (
        MetricSpec(
            "edge_f1",
            ("edge_adherence", "controlled_frames_1_plus", "aggregate", "f1"),
            ("edge_adherence", "base_frames_1_plus", "aggregate", "f1"),
            HIGHER_IS_BETTER,
            after_first_frame=True,
        ),
        MetricSpec(
            "edge_chamfer",
            ("edge_adherence", "controlled_frames_1_plus", "aggregate", "symmetric_chamfer"),
            ("edge_adherence", "base_frames_1_plus", "aggregate", "symmetric_chamfer"),
            LOWER_IS_BETTER,
            after_first_frame=True,
        ),
        *_VIDEO_HEALTH,
    ),
    "mask": (
        MetricSpec(
            "macro_iou",
            ("frames_1_plus", "controlled", "macro_iou_present"),
            ("frames_1_plus", "base", "macro_iou_present"),
            HIGHER_IS_BETTER,
            after_first_frame=True,
        ),
        MetricSpec(
            "pixel_agreement",
            ("frames_1_plus", "controlled", "pixel_agreement"),
            ("frames_1_plus", "base", "pixel_agreement"),
            HIGHER_IS_BETTER,
            after_first_frame=True,
        ),
        MetricSpec(
            "boundary_f1",
            ("frames_1_plus", "controlled_boundary_f1"),
            ("frames_1_plus", "base_boundary_f1"),
            HIGHER_IS_BETTER,
            after_first_frame=True,
        ),
        MetricSpec(
            "boundary_chamfer",
            ("frames_1_plus", "controlled_boundary_chamfer"),
            ("frames_1_plus", "base_boundary_chamfer"),
            LOWER_IS_BETTER,
            after_first_frame=True,
        ),
        MetricSpec(
            "semantic_temporal_agreement",
            ("semantic_temporal_agreement", "controlled"),
            ("semantic_temporal_agreement", "base"),
            NO_DIRECTION,
        ),
        *_VIDEO_HEALTH,
    ),
}

# Measured by the inference run, not by an evaluator report.
RUNTIME_SPEC = MetricSpec(RUNTIME_METRIC, (RUNTIME_METRIC,), None, LOWER_IS_BETTER)


def metric_specs(control: str) -> tuple[MetricSpec, ...]:
    """Return every metric aggregated for ``control``, including runtime."""

    if control not in METRIC_REGISTRY:
        raise BenchmarkInputError(
            f"no evaluator is registered for control {control!r}; "
            f"available: {sorted(METRIC_REGISTRY)}"
        )
    return (*METRIC_REGISTRY[control], RUNTIME_SPEC)


def _reject_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise BenchmarkInputError(f"duplicate JSON object key {key!r}")
        result[key] = value
    return result


def _reject_constant(name: str) -> None:
    raise BenchmarkInputError(f"non-finite JSON number {name} is not allowed")


def read_json_bytes(path: str | os.PathLike[str]) -> tuple[Any, bytes]:
    """Read a JSON file strictly and return ``(value, raw_bytes)``.

    Duplicate object keys and ``NaN``/``Infinity`` are rejected.  The raw bytes
    are returned so callers can hash exactly what was parsed.
    """

    location = os.fspath(path)
    try:
        with open(location, "rb") as handle:
            raw = handle.read()
        text = raw.decode("utf-8")
    except (OSError, UnicodeDecodeError) as error:
        raise BenchmarkInputError(f"{location}: cannot read file: {error}") from error
    try:
        value = json.loads(
            text,
            object_pairs_hook=_reject_duplicate_keys,
            parse_constant=_reject_constant,
        )
    except BenchmarkInputError as error:
        raise BenchmarkInputError(f"{location}: {error}") from error
    except json.JSONDecodeError as error:
        raise BenchmarkInputError(
            f"{location}: invalid JSON at line {error.lineno} column {error.colno}: {error.msg}"
        ) from error
    except (ValueError, RecursionError) as error:
        raise BenchmarkInputError(f"{location}: invalid JSON: {error}") from error
    return value, raw


def require_number(value: Any, path: str) -> float:
    """Return ``value`` if it is a finite, non-boolean number."""

    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise BenchmarkInputError(f"{path}: must be a number, got {type(value).__name__}")
    if isinstance(value, float) and not math.isfinite(value):
        raise BenchmarkInputError(f"{path}: must be finite, got {value!r}")
    try:
        return float(value)
    except OverflowError:
        raise BenchmarkInputError(f"{path}: integer is too large to use as a number") from None


def _read_path(report: Mapping[str, Any], path: tuple[str, ...]) -> float | None:
    """Follow ``path``; only the final value may be ``null`` (not measured)."""

    current: Any = report
    for depth, key in enumerate(path):
        location = ".".join(path[: depth + 1])
        if not isinstance(current, dict):
            raise BenchmarkInputError(
                f"{'.'.join(path[:depth]) or 'report'}: must be an object, "
                f"got {type(current).__name__}"
            )
        if key not in current:
            raise BenchmarkInputError(f"{location}: missing from the evaluation report")
        current = current[key]
    if current is None:
        return None
    return require_number(current, ".".join(path))


def extract_metrics(control: str, report: Any) -> dict[str, dict[str, float | None]]:
    """Read every registered metric for ``control`` from one evaluator report.

    Returns ``{metric: {"controlled": value_or_None, "base": value_or_None}}``.
    ``None`` means the evaluator reported no measurement.
    """

    if control not in METRIC_REGISTRY:
        metric_specs(control)
    if not isinstance(report, dict):
        raise BenchmarkInputError(f"report: must be an object, got {type(report).__name__}")
    frames = report.get("frames")
    if type(frames) is not int or frames < 1:
        raise BenchmarkInputError(f"frames: must be a positive integer, got {frames!r}")

    values: dict[str, dict[str, float | None]] = {}
    for spec in METRIC_REGISTRY[control]:
        if spec.after_first_frame and frames == 1:
            values[spec.name] = {"controlled": None, "base": None}
            continue
        values[spec.name] = {
            "controlled": _read_path(report, spec.controlled_path),
            "base": None if spec.base_path is None else _read_path(report, spec.base_path),
        }
    return values
