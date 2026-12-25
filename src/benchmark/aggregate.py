"""Aggregate per-run metric values across videos and repeated seeds.

The video is the unit of analysis.  A video's value is the mean over its seeds,
so repeating seeds narrows a video's estimate without inflating the sample size.
"""

from __future__ import annotations

import random
import statistics
from dataclasses import dataclass
from typing import Any, Sequence

from .metrics import LOWER_IS_BETTER, NO_DIRECTION, MetricSpec


BOOTSTRAP_RESAMPLES = 2000
BOOTSTRAP_CONFIDENCE = 0.95
BOOTSTRAP_SEED = 0


@dataclass(frozen=True)
class RunValue:
    """One metric measured in one run (one video with one seed)."""

    video_id: str
    seed: int
    controlled: float | None
    base: float | None


def summarize(values: Sequence[float]) -> dict[str, Any] | None:
    """Return count, mean, sample standard deviation, median, min and max."""

    if not values:
        return None
    return {
        "videos": len(values),
        "mean": statistics.fmean(values),
        "std": statistics.stdev(values) if len(values) > 1 else None,
        "median": statistics.median(values),
        "min": min(values),
        "max": max(values),
    }


def bootstrap_mean_interval(
    values: Sequence[float],
    *,
    resamples: int = BOOTSTRAP_RESAMPLES,
    confidence: float = BOOTSTRAP_CONFIDENCE,
    seed: int = BOOTSTRAP_SEED,
) -> tuple[float, float] | None:
    """Percentile bootstrap interval for the mean, or ``None`` below two values.

    The generator is seeded, so the same values always give the same interval.
    """

    if resamples < 1:
        raise ValueError("resamples must be positive")
    if not 0.0 < confidence < 1.0:
        raise ValueError("confidence must be in (0, 1)")
    if len(values) < 2:
        return None
    generator = random.Random(seed)
    count = len(values)
    means = sorted(
        statistics.fmean(generator.choices(values, k=count)) for _ in range(resamples)
    )
    # Drop the same number of resampled means from each end.
    dropped = min(int((1.0 - confidence) / 2.0 * resamples), (resamples - 1) // 2)
    return means[dropped], means[resamples - 1 - dropped]


def _group_by_video(runs: Sequence[RunValue]) -> dict[str, list[RunValue]]:
    grouped: dict[str, list[RunValue]] = {}
    for run in runs:
        grouped.setdefault(run.video_id, []).append(run)
    return {video_id: grouped[video_id] for video_id in sorted(grouped)}


def aggregate_metric(spec: MetricSpec, runs: Sequence[RunValue]) -> dict[str, Any]:
    """Summarize one metric over all runs of one control.

    ``delta`` is ``controlled - base`` per video, with the sign flipped for
    lower-is-better metrics so a positive delta always means the controlled
    video is better.  Metrics without a direction keep the raw signed delta and
    report no win rate.

    ``controlled``, ``base`` and ``delta`` each count the videos that have that
    value.  Only runs with both values enter the delta, so when some values are
    missing the mean delta need not equal the difference of the two means.
    """

    sign = -1.0 if spec.direction == LOWER_IS_BETTER else 1.0
    controlled: list[float] = []
    base: list[float] = []
    deltas: list[float] = []
    seed_stds: list[float] = []
    for video_runs in _group_by_video(runs).values():
        controlled_values = [run.controlled for run in video_runs if run.controlled is not None]
        base_values = [run.base for run in video_runs if run.base is not None]
        paired = [
            sign * (run.controlled - run.base)
            for run in video_runs
            if run.controlled is not None and run.base is not None
        ]
        if controlled_values:
            controlled.append(statistics.fmean(controlled_values))
        if base_values:
            base.append(statistics.fmean(base_values))
        if paired:
            deltas.append(statistics.fmean(paired))
        if len(controlled_values) > 1:
            seed_stds.append(statistics.stdev(controlled_values))

    delta: dict[str, Any] | None = None
    if deltas:
        interval = bootstrap_mean_interval(deltas)
        delta = {
            "videos": len(deltas),
            "mean": statistics.fmean(deltas),
            "ci_low": None if interval is None else interval[0],
            "ci_high": None if interval is None else interval[1],
            "win_rate": (
                None
                if spec.direction == NO_DIRECTION
                else sum(value > 0.0 for value in deltas) / len(deltas)
            ),
        }
    return {
        "direction": spec.direction,
        "runs": len(runs),
        "missing_controlled_runs": sum(run.controlled is None for run in runs),
        "missing_base_runs": (
            None if spec.base_path is None else sum(run.base is None for run in runs)
        ),
        "controlled": summarize(controlled),
        "base": summarize(base),
        "delta": delta,
        "seed_spread": (
            {"videos": len(seed_stds), "mean_std": statistics.fmean(seed_stds)}
            if seed_stds
            else None
        ),
    }
