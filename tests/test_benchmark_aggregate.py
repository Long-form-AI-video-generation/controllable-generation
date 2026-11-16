"""Tests for aggregating benchmark metrics across videos and seeds."""

from __future__ import annotations

import math
import random
import statistics
import unittest

from src.benchmark.aggregate import (
    RunValue,
    aggregate_metric,
    bootstrap_mean_interval,
    summarize,
)
from src.benchmark.metrics import (
    HIGHER_IS_BETTER,
    LOWER_IS_BETTER,
    NO_DIRECTION,
    MetricSpec,
)


def _spec(direction: str, *, base: bool = True) -> MetricSpec:
    return MetricSpec("metric", ("controlled",), ("base",) if base else None, direction)


HIGHER = _spec(HIGHER_IS_BETTER)
LOWER = _spec(LOWER_IS_BETTER)


class SummarizeTests(unittest.TestCase):
    def test_hand_computed_statistics(self) -> None:
        summary = summarize([1.0, 2.0, 3.0, 6.0])
        self.assertEqual(summary["videos"], 4)
        self.assertAlmostEqual(summary["mean"], 3.0)
        self.assertAlmostEqual(summary["std"], math.sqrt(14.0 / 3.0))
        self.assertAlmostEqual(summary["median"], 2.5)
        self.assertEqual((summary["min"], summary["max"]), (1.0, 6.0))

    def test_single_value_has_no_standard_deviation(self) -> None:
        summary = summarize([0.4])
        self.assertEqual(summary["videos"], 1)
        self.assertEqual(summary["mean"], 0.4)
        self.assertIsNone(summary["std"])

    def test_no_values_gives_no_summary(self) -> None:
        self.assertIsNone(summarize([]))


class BootstrapTests(unittest.TestCase):
    VALUES = [0.1, 0.4, 0.2, 0.5, 0.3, 0.6, 0.25, 0.35]

    def test_interval_is_deterministic_and_contains_the_mean(self) -> None:
        first = bootstrap_mean_interval(self.VALUES)
        second = bootstrap_mean_interval(self.VALUES)
        self.assertEqual(first, second)
        low, high = first
        mean = sum(self.VALUES) / len(self.VALUES)
        self.assertLess(low, mean)
        self.assertGreater(high, mean)
        self.assertGreaterEqual(low, min(self.VALUES))
        self.assertLessEqual(high, max(self.VALUES))

    def test_bounds_drop_the_same_number_of_means_from_each_end(self) -> None:
        # Recompute the resampled means the documented way and pin both bounds.
        generator = random.Random(0)
        means = sorted(
            statistics.fmean(generator.choices(self.VALUES, k=len(self.VALUES)))
            for _ in range(2000)
        )
        self.assertEqual(bootstrap_mean_interval(self.VALUES), (means[50], means[1949]))
        self.assertEqual(
            bootstrap_mean_interval(self.VALUES, confidence=0.5), (means[500], means[1499])
        )

        generator = random.Random(7)
        few = sorted(
            statistics.fmean(generator.choices(self.VALUES, k=len(self.VALUES)))
            for _ in range(10)
        )
        self.assertEqual(
            bootstrap_mean_interval(self.VALUES, resamples=10, confidence=0.6, seed=7),
            (few[2], few[7]),
        )

    def test_one_resample_gives_a_single_point(self) -> None:
        low, high = bootstrap_mean_interval(self.VALUES, resamples=1)
        self.assertEqual(low, high)

    def test_different_seed_changes_the_interval(self) -> None:
        self.assertNotEqual(
            bootstrap_mean_interval(self.VALUES, seed=0),
            bootstrap_mean_interval(self.VALUES, seed=1),
        )

    def test_wider_confidence_gives_a_wider_interval(self) -> None:
        narrow = bootstrap_mean_interval(self.VALUES, confidence=0.5)
        wide = bootstrap_mean_interval(self.VALUES, confidence=0.99)
        self.assertLess(wide[0], narrow[0])
        self.assertGreater(wide[1], narrow[1])

    def test_identical_values_collapse_to_a_point(self) -> None:
        low, high = bootstrap_mean_interval([0.25] * 6)
        self.assertAlmostEqual(low, 0.25)
        self.assertAlmostEqual(high, 0.25)

    def test_fewer_than_two_values_has_no_interval(self) -> None:
        self.assertIsNone(bootstrap_mean_interval([]))
        self.assertIsNone(bootstrap_mean_interval([0.3]))

    def test_invalid_settings_are_rejected(self) -> None:
        with self.assertRaises(ValueError):
            bootstrap_mean_interval(self.VALUES, resamples=0)
        for confidence in (0.0, 1.0, 1.5):
            with self.subTest(confidence=confidence):
                with self.assertRaises(ValueError):
                    bootstrap_mean_interval(self.VALUES, confidence=confidence)


class AggregateMetricTests(unittest.TestCase):
    def test_seeds_are_averaged_per_video_before_aggregating(self) -> None:
        runs = [
            RunValue("v1", 0, 0.6, 0.4),
            RunValue("v1", 1, 0.8, 0.4),
            RunValue("v2", 0, 0.5, 0.5),
        ]
        result = aggregate_metric(HIGHER, runs)
        self.assertEqual(result["runs"], 3)
        # Two videos, not three runs: v1 -> 0.7, v2 -> 0.5.
        self.assertEqual(result["controlled"]["videos"], 2)
        self.assertAlmostEqual(result["controlled"]["mean"], 0.6)
        self.assertAlmostEqual(result["controlled"]["std"], math.sqrt(0.02))
        self.assertAlmostEqual(result["base"]["mean"], 0.45)
        # Deltas: v1 -> mean(0.2, 0.4) = 0.3, v2 -> 0.0.
        self.assertEqual(result["delta"]["videos"], 2)
        self.assertAlmostEqual(result["delta"]["mean"], 0.15)
        self.assertAlmostEqual(result["delta"]["win_rate"], 0.5)
        # Only v1 has repeated seeds.
        self.assertEqual(result["seed_spread"]["videos"], 1)
        self.assertAlmostEqual(result["seed_spread"]["mean_std"], math.sqrt(0.02))

    def test_lower_is_better_flips_the_delta_sign(self) -> None:
        runs = [RunValue("v1", 0, 3.0, 7.0), RunValue("v2", 0, 6.0, 5.0)]
        result = aggregate_metric(LOWER, runs)
        # Improvement is base - controlled: +4 and -1.
        self.assertAlmostEqual(result["delta"]["mean"], 1.5)
        self.assertAlmostEqual(result["delta"]["win_rate"], 0.5)
        self.assertAlmostEqual(result["controlled"]["mean"], 4.5)

        same_runs_higher = aggregate_metric(HIGHER, runs)
        self.assertAlmostEqual(same_runs_higher["delta"]["mean"], -1.5)

    def test_metric_without_direction_keeps_the_raw_delta(self) -> None:
        runs = [RunValue("v1", 0, 5.0, 4.0), RunValue("v2", 0, 6.0, 4.0)]
        result = aggregate_metric(_spec(NO_DIRECTION), runs)
        self.assertAlmostEqual(result["delta"]["mean"], 1.5)
        self.assertIsNone(result["delta"]["win_rate"])

    def test_ties_are_not_wins(self) -> None:
        runs = [RunValue("v1", 0, 0.5, 0.5), RunValue("v2", 0, 0.5, 0.5)]
        self.assertEqual(aggregate_metric(HIGHER, runs)["delta"]["win_rate"], 0.0)

    def test_metric_without_base_has_no_delta(self) -> None:
        runs = [RunValue("v1", 0, 9.0, None), RunValue("v2", 0, 7.0, None)]
        result = aggregate_metric(_spec(NO_DIRECTION, base=False), runs)
        self.assertAlmostEqual(result["controlled"]["mean"], 8.0)
        self.assertIsNone(result["base"])
        self.assertIsNone(result["delta"])
        self.assertIsNone(result["seed_spread"])
        self.assertIsNone(result["missing_base_runs"])

    def test_a_seed_without_a_base_is_left_out_of_the_delta_only(self) -> None:
        runs = [RunValue("v1", 0, 0.9, None), RunValue("v1", 1, 0.1, 0.5)]
        result = aggregate_metric(HIGHER, runs)
        self.assertAlmostEqual(result["controlled"]["mean"], 0.5)
        self.assertAlmostEqual(result["base"]["mean"], 0.5)
        # Only seed 1 is paired, so the delta is 0.1 - 0.5, not 0.5 - 0.5.
        self.assertAlmostEqual(result["delta"]["mean"], -0.4)
        self.assertEqual(result["missing_base_runs"], 1)

    def test_missing_values_are_counted_and_excluded(self) -> None:
        runs = [
            RunValue("v1", 0, None, None),
            RunValue("v1", 1, 0.8, 0.4),
            RunValue("v2", 0, None, 0.3),
            RunValue("v3", 0, 0.6, None),
        ]
        result = aggregate_metric(HIGHER, runs)
        self.assertEqual(result["missing_controlled_runs"], 2)
        self.assertEqual(result["missing_base_runs"], 2)
        self.assertEqual(result["controlled"]["videos"], 2)  # v1, v3
        self.assertAlmostEqual(result["controlled"]["mean"], 0.7)
        self.assertEqual(result["base"]["videos"], 2)  # v1, v2
        self.assertEqual(result["delta"]["videos"], 1)  # only v1 has a pair
        self.assertAlmostEqual(result["delta"]["mean"], 0.4)
        self.assertIsNone(result["delta"]["ci_low"])
        self.assertIsNone(result["seed_spread"])

    def test_all_values_missing(self) -> None:
        result = aggregate_metric(HIGHER, [RunValue("v1", 0, None, None)])
        self.assertIsNone(result["controlled"])
        self.assertIsNone(result["delta"])
        self.assertEqual(result["missing_controlled_runs"], 1)

    def test_result_does_not_depend_on_run_order(self) -> None:
        runs = [
            RunValue(f"v{index}", seed, 0.5 + 0.03 * index + 0.01 * seed, 0.4 + 0.01 * index)
            for index in range(8)
            for seed in (0, 1)
        ]
        self.assertEqual(
            aggregate_metric(HIGHER, runs),
            aggregate_metric(HIGHER, list(reversed(runs))),
        )

    def test_interval_brackets_the_mean_delta(self) -> None:
        runs = [
            RunValue(f"v{index}", 0, 0.5 + 0.02 * index, 0.4 - 0.01 * index)
            for index in range(10)
        ]
        delta = aggregate_metric(HIGHER, runs)["delta"]
        self.assertLess(delta["ci_low"], delta["mean"])
        self.assertGreater(delta["ci_high"], delta["mean"])
        self.assertEqual(delta["win_rate"], 1.0)


if __name__ == "__main__":
    unittest.main()
