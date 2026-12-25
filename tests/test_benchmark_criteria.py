"""Tests for benchmark acceptance criteria."""

from __future__ import annotations

import copy
import json
import tempfile
import unittest
from pathlib import Path
from typing import Any

from src.benchmark.aggregate import RunValue, aggregate_metric
from src.benchmark.criteria import (
    CRITERIA_SCHEMA_VERSION,
    FAIL,
    NOT_EVALUATED,
    PASS,
    STATISTICS,
    evaluate_criteria,
    evaluate_criterion,
    load_criteria,
    overall_status,
    validate_criteria,
)
from src.benchmark.metrics import BenchmarkInputError, metric_specs


def _criterion(**overrides: Any) -> dict[str, Any]:
    criterion = {
        "id": "canny-f1-improves",
        "control": "canny",
        "metric": "edge_f1",
        "statistic": "delta_mean",
        "op": ">",
        "threshold": 0.0,
        "min_videos": 2,
    }
    criterion.update(overrides)
    return criterion


def _document(*criteria: dict[str, Any]) -> dict[str, Any]:
    return {"schema_version": CRITERIA_SCHEMA_VERSION, "criteria": list(criteria or [_criterion()])}


def _controls() -> dict[str, Any]:
    """Canny aggregates over three videos; video v1 has two seeds.

    edge_f1 per video: controlled 0.7, 0.5, 0.6 and base 0.4, 0.5, 0.3, so the
    deltas are 0.3, 0.0, 0.3 (mean 0.2, win rate 2/3).
    """

    f1_runs = [
        RunValue("v1", 0, 0.6, 0.4),
        RunValue("v1", 1, 0.8, 0.4),
        RunValue("v2", 0, 0.5, 0.5),
        RunValue("v3", 0, 0.6, 0.3),
    ]
    runtime_runs = [
        RunValue("v1", 0, 500.0, None),
        RunValue("v1", 1, 520.0, None),
        RunValue("v2", 0, 480.0, None),
        RunValue("v3", 0, None, None),
    ]
    empty = [RunValue("v1", 0, None, None)]
    metrics = {}
    for spec in metric_specs("canny"):
        runs = {"edge_f1": f1_runs, "runtime_seconds": runtime_runs}.get(spec.name, empty)
        metrics[spec.name] = aggregate_metric(spec, runs)
    return {"canny": {"videos": 3, "runs": 4, "seeds": [0, 1], "metrics": metrics}}


class ValidateCriteriaTests(unittest.TestCase):
    def test_valid_document_returns_its_criteria(self) -> None:
        document = _document(_criterion(), _criterion(id="second", statistic="win_rate"))
        self.assertEqual(validate_criteria(document), document["criteria"])

    def test_every_statistic_and_operator_is_accepted(self) -> None:
        for statistic in STATISTICS:
            for op in (">", ">=", "<", "<="):
                with self.subTest(statistic=statistic, op=op):
                    validate_criteria(_document(_criterion(statistic=statistic, op=op)))

    def test_runtime_and_mask_metrics_are_accepted(self) -> None:
        validate_criteria(
            _document(
                _criterion(metric="runtime_seconds", statistic="controlled_mean", op="<="),
                _criterion(id="mask", control="mask", metric="macro_iou"),
            )
        )

    def test_malformed_documents_are_rejected(self) -> None:
        cases: dict[str, tuple[Any, str]] = {
            "not an object": ([], "criteria file: must be an object"),
            "missing criteria": (
                {"schema_version": CRITERIA_SCHEMA_VERSION},
                r"missing required fields \['criteria'\]",
            ),
            "unknown top-level field": (
                {**_document(), "notes": "x"},
                r"unknown fields \['notes'\]",
            ),
            "wrong version": (
                {"schema_version": "benchmark-criteria-v2", "criteria": [_criterion()]},
                "schema_version: must be exactly",
            ),
            "empty criteria": (
                {"schema_version": CRITERIA_SCHEMA_VERSION, "criteria": []},
                "criteria: must be a nonempty array",
            ),
            "criteria not a list": (
                {"schema_version": CRITERIA_SCHEMA_VERSION, "criteria": {}},
                "criteria: must be a nonempty array",
            ),
        }
        for name, (document, pattern) in cases.items():
            with self.subTest(case=name):
                with self.assertRaisesRegex(BenchmarkInputError, pattern):
                    validate_criteria(document)

    def test_malformed_criteria_are_rejected(self) -> None:
        cases: dict[str, tuple[dict[str, Any], str]] = {
            "empty id": ({"id": ""}, r"criteria\[0\]\.id: must be a nonempty string"),
            "unknown control": ({"control": "depth"}, r"criteria\[0\]\.control: must be one of"),
            "metric of another control": (
                {"metric": "macro_iou"},
                r"criteria\[0\]\.metric: must be one of .* for control 'canny'",
            ),
            "unknown statistic": (
                {"statistic": "p_value"},
                r"criteria\[0\]\.statistic: must be one of",
            ),
            "unknown operator": ({"op": "=="}, r"criteria\[0\]\.op: must be one of"),
            "string threshold": (
                {"threshold": "0.1"},
                r"criteria\[0\]\.threshold: must be a number",
            ),
            "boolean threshold": (
                {"threshold": True},
                r"criteria\[0\]\.threshold: must be a number",
            ),
            "nan threshold": (
                {"threshold": float("nan")},
                r"criteria\[0\]\.threshold: must be finite",
            ),
            "zero min_videos": (
                {"min_videos": 0},
                r"criteria\[0\]\.min_videos: must be a positive integer",
            ),
            "float min_videos": (
                {"min_videos": 2.0},
                r"criteria\[0\]\.min_videos: must be a positive integer",
            ),
            "extra field": ({"note": "x"}, r"criteria\[0\]: unknown fields \['note'\]"),
        }
        for name, (overrides, pattern) in cases.items():
            with self.subTest(case=name):
                with self.assertRaisesRegex(BenchmarkInputError, pattern):
                    validate_criteria(_document(_criterion(**overrides)))

    def test_missing_field_and_duplicate_id_are_rejected(self) -> None:
        incomplete = _criterion()
        del incomplete["min_videos"]
        with self.assertRaisesRegex(BenchmarkInputError, r"missing required fields \['min_videos'\]"):
            validate_criteria(_document(incomplete))
        with self.assertRaisesRegex(BenchmarkInputError, r"criteria\[1\]\.id: duplicate criterion id"):
            validate_criteria(_document(_criterion(), _criterion()))


class ExampleCriteriaFileTests(unittest.TestCase):
    def test_documented_example_is_a_valid_criteria_file(self) -> None:
        path = Path(__file__).resolve().parents[1] / "docs" / "benchmark" / "example_criteria.json"
        criteria, raw = load_criteria(path)
        self.assertEqual(len(criteria), 6)
        self.assertEqual(raw, path.read_bytes())

    def test_load_errors_name_the_file(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "criteria.json"
            path.write_text(json.dumps(_document(_criterion(op="!="))), encoding="utf-8")
            with self.assertRaisesRegex(BenchmarkInputError, r"criteria\[0\]\.op") as raised:
                load_criteria(path)
            self.assertIn(str(path), str(raised.exception))


class EvaluateCriteriaTests(unittest.TestCase):
    def setUp(self) -> None:
        self.controls = _controls()

    def _check(self, **overrides: Any) -> dict[str, Any]:
        return evaluate_criterion(_criterion(**overrides), self.controls)

    def test_each_statistic_reads_the_right_value(self) -> None:
        expected = {
            "controlled_mean": 0.6,
            "base_mean": 0.4,
            "delta_mean": 0.2,
            "win_rate": 2.0 / 3.0,
        }
        for statistic, value in expected.items():
            with self.subTest(statistic=statistic):
                result = self._check(statistic=statistic)
                self.assertAlmostEqual(result["value"], value)
                self.assertEqual(result["videos"], 3)
        interval = self.controls["canny"]["metrics"]["edge_f1"]["delta"]
        self.assertEqual(self._check(statistic="delta_ci_low")["value"], interval["ci_low"])
        self.assertEqual(self._check(statistic="delta_ci_high")["value"], interval["ci_high"])

    def test_pass_and_fail(self) -> None:
        passed = self._check(threshold=0.1)
        self.assertEqual((passed["status"], passed["reason"]), (PASS, None))
        failed = self._check(threshold=0.25)
        self.assertEqual((failed["status"], failed["reason"]), (FAIL, None))

    def test_operators_at_the_boundary(self) -> None:
        value = self._check()["value"]
        expected = {">": FAIL, ">=": PASS, "<": FAIL, "<=": PASS}
        for op, status in expected.items():
            with self.subTest(op=op):
                self.assertEqual(self._check(op=op, threshold=value)["status"], status)

    def test_too_few_videos_is_not_evaluated(self) -> None:
        result = self._check(threshold=-1.0, min_videos=4)
        self.assertEqual(result["status"], NOT_EVALUATED)
        self.assertEqual(result["reason"], "3 videos measured; 4 required")
        self.assertEqual(self._check(threshold=-1.0, min_videos=3)["status"], PASS)

    def test_seed_spread_counts_only_videos_with_repeated_seeds(self) -> None:
        result = self._check(statistic="seed_std_mean", op="<", threshold=1.0, min_videos=1)
        self.assertEqual((result["status"], result["videos"]), (PASS, 1))
        short = self._check(statistic="seed_std_mean", op="<", threshold=1.0, min_videos=2)
        self.assertEqual(short["status"], NOT_EVALUATED)

    def test_runtime_uses_only_runs_that_recorded_it(self) -> None:
        result = self._check(
            metric="runtime_seconds", statistic="controlled_mean", op="<=", threshold=600.0
        )
        self.assertEqual((result["status"], result["videos"]), (PASS, 2))
        self.assertAlmostEqual(result["value"], 495.0)

    def test_unavailable_statistics_are_not_evaluated(self) -> None:
        cases = {
            "metric with no base": {"metric": "runtime_seconds", "statistic": "delta_mean"},
            "metric with no values": {"metric": "edge_chamfer", "statistic": "controlled_mean"},
        }
        for name, overrides in cases.items():
            with self.subTest(case=name):
                result = self._check(min_videos=1, threshold=-1e9, **overrides)
                self.assertEqual(result["status"], NOT_EVALUATED)
                self.assertIn("is not available", result["reason"])
                self.assertIsNone(result["value"])

    def test_control_without_runs_is_not_evaluated(self) -> None:
        result = self._check(control="mask", metric="macro_iou")
        self.assertEqual(result["status"], NOT_EVALUATED)
        self.assertEqual(result["reason"], "the manifest has no runs for control 'mask'")
        self.assertEqual(result["videos"], 0)

    def test_results_keep_the_criterion_and_do_not_change_inputs(self) -> None:
        criteria = [_criterion(), _criterion(id="strict", threshold=0.9)]
        snapshot = copy.deepcopy((criteria, self.controls))
        results = evaluate_criteria(criteria, self.controls)
        self.assertEqual((criteria, self.controls), snapshot)
        self.assertEqual([result["id"] for result in results], ["canny-f1-improves", "strict"])
        self.assertEqual([result["status"] for result in results], [PASS, FAIL])
        for criterion, result in zip(criteria, results):
            self.assertEqual({key: result[key] for key in criterion}, criterion)


class OverallStatusTests(unittest.TestCase):
    def test_status_rules(self) -> None:
        def results(*statuses: str) -> list[dict[str, Any]]:
            return [{"status": status} for status in statuses]

        self.assertEqual(overall_status(results(PASS, PASS)), PASS)
        self.assertEqual(overall_status(results(PASS, FAIL)), FAIL)
        self.assertEqual(overall_status(results(PASS, NOT_EVALUATED)), "incomplete")
        self.assertEqual(overall_status(results(NOT_EVALUATED, FAIL)), FAIL)


if __name__ == "__main__":
    unittest.main()
