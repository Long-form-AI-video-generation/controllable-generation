"""Tests for reading benchmark metrics out of evaluator reports."""

from __future__ import annotations

import copy
import tempfile
import unittest
from pathlib import Path
from typing import Any

from src.benchmark.metrics import (
    METRIC_REGISTRY,
    RUNTIME_METRIC,
    BenchmarkInputError,
    extract_metrics,
    metric_specs,
    read_json_bytes,
)

try:
    import cv2
    import numpy as np
except ImportError:
    cv2 = None
    np = None


def _edge_sequence(f1: float | None, chamfer: float | None) -> dict[str, Any]:
    return {
        "aggregate": {"precision": f1, "recall": f1, "f1": f1, "symmetric_chamfer": chamfer},
        "status_counts": {"ok": 4, "both_empty": 0, "empty_reference": 0, "empty_prediction": 0},
        "per_frame": [],
    }


def canny_report() -> dict[str, Any]:
    """Same keys as ``evaluate`` in ``src/sketch_models/evaluate.py``."""

    return {
        "frames": 5,
        "edge_adherence": {
            "base_all": _edge_sequence(0.35, 6.5),
            "controlled_all": _edge_sequence(0.65, 2.5),
            "base_frames_1_plus": _edge_sequence(0.3, 7.0),
            "controlled_frames_1_plus": _edge_sequence(0.6, 3.0),
            "delta_f1_all": 0.3,
            "delta_f1_frames_1_plus": 0.3,
            "delta_chamfer_all": -4.0,
        },
        "frame_zero": {"base_controlled_mad": 0.5, "reported_separately": True},
        "video_health": {
            "base": {"mean": 120.0, "std": 40.0, "temporal_mad": 4.0},
            "controlled": {"mean": 118.0, "std": 42.0, "temporal_mad": 5.0},
        },
        "base_controlled_pixel_mad": {
            "per_frame": [0.5, 9.0, 9.0, 9.0, 9.0],
            "all_frames": 7.3,
            "frames_1_plus": 9.0,
        },
    }


def mask_report() -> dict[str, Any]:
    """Mirrors the dictionary returned by ``evaluate`` in
    ``src/mask_models/evaluate.py``.  That evaluator needs SegFormer weights,
    so this shape is copied from its source and is not produced by running it.
    """

    def semantic(agreement: float, iou: float) -> dict[str, Any]:
        return {
            "pixel_agreement": agreement,
            "macro_iou_present": iou,
            "per_class_iou": {"0": iou, "12": iou},
        }

    return {
        "frames": 5,
        "matched_evaluator": True,
        "frame_zero": {"base": semantic(0.9, 0.8), "controlled": semantic(0.9, 0.8)},
        "frames_1_plus": {
            "base": semantic(0.5, 0.25),
            "controlled": semantic(0.75, 0.5),
            "base_boundary_f1": 0.2,
            "controlled_boundary_f1": 0.45,
            "base_boundary_chamfer": 9.0,
            "controlled_boundary_chamfer": 4.0,
        },
        "semantic_temporal_agreement": {"reference": 0.95, "base": 0.9, "controlled": 0.92},
        "class_diagnostics": {
            "reference_class_count": 6,
            "base_class_count": 7,
            "controlled_class_count": 6,
        },
        "video_health": {
            "base": {"mean": 120.0, "std": 40.0, "temporal_mad": 4.0},
            "controlled": {"mean": 118.0, "std": 42.0, "temporal_mad": 5.0},
        },
        "base_controlled_pixel_mad": {"all_frames": 7.3, "frames_1_plus": 9.0},
    }


REPORTS = {"canny": canny_report, "mask": mask_report}


class RegistryTests(unittest.TestCase):
    def test_every_control_has_a_report_builder_in_these_tests(self) -> None:
        self.assertEqual(set(METRIC_REGISTRY), set(REPORTS))

    def test_metric_names_are_unique_per_control(self) -> None:
        for control in METRIC_REGISTRY:
            names = [spec.name for spec in metric_specs(control)]
            self.assertEqual(len(names), len(set(names)), control)
            self.assertEqual(names[-1], RUNTIME_METRIC)

    def test_unregistered_control_is_rejected(self) -> None:
        for control in ("depth", "pose", ""):
            with self.subTest(control=control):
                with self.assertRaisesRegex(BenchmarkInputError, "no evaluator is registered"):
                    metric_specs(control)
                with self.assertRaisesRegex(BenchmarkInputError, "no evaluator is registered"):
                    extract_metrics(control, canny_report())


class ExtractionTests(unittest.TestCase):
    def test_canny_values_come_from_frames_one_onward(self) -> None:
        values = extract_metrics("canny", canny_report())
        self.assertEqual(values["edge_f1"], {"controlled": 0.6, "base": 0.3})
        self.assertEqual(values["edge_chamfer"], {"controlled": 3.0, "base": 7.0})
        self.assertEqual(values["temporal_mad"], {"controlled": 5.0, "base": 4.0})
        self.assertEqual(values["control_effect_mad"], {"controlled": 9.0, "base": None})

    def test_mask_values(self) -> None:
        values = extract_metrics("mask", mask_report())
        self.assertEqual(values["macro_iou"], {"controlled": 0.5, "base": 0.25})
        self.assertEqual(values["pixel_agreement"], {"controlled": 0.75, "base": 0.5})
        self.assertEqual(values["boundary_f1"], {"controlled": 0.45, "base": 0.2})
        self.assertEqual(values["boundary_chamfer"], {"controlled": 4.0, "base": 9.0})
        self.assertEqual(
            values["semantic_temporal_agreement"], {"controlled": 0.92, "base": 0.9}
        )

    def test_every_registered_path_resolves(self) -> None:
        for control, build in REPORTS.items():
            values = extract_metrics(control, build())
            for spec in METRIC_REGISTRY[control]:
                with self.subTest(control=control, metric=spec.name):
                    self.assertIsNotNone(values[spec.name]["controlled"])
                    self.assertEqual(values[spec.name]["base"] is None, spec.base_path is None)

    def test_null_values_are_missing_measurements(self) -> None:
        report = canny_report()
        report["edge_adherence"]["controlled_frames_1_plus"]["aggregate"]["symmetric_chamfer"] = None
        self.assertIsNone(extract_metrics("canny", report)["edge_chamfer"]["controlled"])

    def test_one_frame_clip_has_no_frames_one_plus_values(self) -> None:
        report = canny_report()
        report["frames"] = 1
        report["edge_adherence"]["base_frames_1_plus"] = None
        report["edge_adherence"]["controlled_frames_1_plus"] = None
        report["base_controlled_pixel_mad"]["frames_1_plus"] = None
        values = extract_metrics("canny", report)
        self.assertEqual(values["edge_f1"], {"controlled": None, "base": None})
        self.assertIsNone(values["control_effect_mad"]["controlled"])
        self.assertEqual(values["temporal_mad"]["controlled"], 5.0)

    def test_one_frame_mask_clip_ignores_frame_zero_numbers(self) -> None:
        # For one frame the mask evaluator fills frames_1_plus from frame 0,
        # the reference image, which is not an adherence measurement.
        report = mask_report()
        report["frames"] = 1
        values = extract_metrics("mask", report)
        for name in ("macro_iou", "pixel_agreement", "boundary_f1", "boundary_chamfer"):
            with self.subTest(metric=name):
                self.assertEqual(values[name], {"controlled": None, "base": None})
        self.assertEqual(values["semantic_temporal_agreement"]["controlled"], 0.92)

    def test_null_sections_are_rejected_in_multi_frame_reports(self) -> None:
        cases = {
            "edge_adherence": lambda r: r.update(edge_adherence=None),
            "controlled_frames_1_plus": lambda r: r["edge_adherence"].update(
                controlled_frames_1_plus=None
            ),
            "video_health": lambda r: r.update(video_health=None),
            "base_controlled_pixel_mad": lambda r: r.update(base_controlled_pixel_mad=None),
        }
        for section, mutate in cases.items():
            with self.subTest(section=section):
                report = canny_report()
                mutate(report)
                with self.assertRaisesRegex(
                    BenchmarkInputError, rf"{section}: must be an object, got NoneType"
                ):
                    extract_metrics("canny", report)

    def test_null_video_health_is_rejected_even_for_one_frame(self) -> None:
        report = canny_report()
        report["frames"] = 1
        report["video_health"] = None
        with self.assertRaisesRegex(BenchmarkInputError, "video_health: must be an object"):
            extract_metrics("canny", report)

    def test_integers_are_returned_as_floats_and_huge_ones_rejected(self) -> None:
        report = canny_report()
        report["video_health"]["controlled"]["temporal_mad"] = 5
        value = extract_metrics("canny", report)["temporal_mad"]["controlled"]
        self.assertIs(type(value), float)
        report["video_health"]["controlled"]["temporal_mad"] = 10**400
        with self.assertRaisesRegex(BenchmarkInputError, "integer is too large"):
            extract_metrics("canny", report)

    def test_malformed_reports_are_rejected(self) -> None:
        def drop(report: dict[str, Any]) -> None:
            del report["edge_adherence"]["controlled_frames_1_plus"]["aggregate"]["f1"]

        cases = {
            "missing leaf": (drop, r"aggregate\.f1: missing from the evaluation report"),
            "missing section": (
                lambda r: r.pop("video_health"),
                "video_health: missing from the evaluation report",
            ),
            "string value": (
                lambda r: r["video_health"]["controlled"].update(temporal_mad="5.0"),
                r"temporal_mad: must be a number, got str",
            ),
            "boolean value": (
                lambda r: r["video_health"]["controlled"].update(temporal_mad=True),
                r"temporal_mad: must be a number, got bool",
            ),
            "nan value": (
                lambda r: r["video_health"]["base"].update(temporal_mad=float("nan")),
                r"temporal_mad: must be finite",
            ),
            "section is a list": (
                lambda r: r.update(video_health=[]),
                "video_health: must be an object, got list",
            ),
            "frames missing": (lambda r: r.pop("frames"), "frames: must be a positive integer"),
            "frames zero": (lambda r: r.update(frames=0), "frames: must be a positive integer"),
            "frames boolean": (lambda r: r.update(frames=True), "frames: must be a positive integer"),
        }
        for name, (mutate, pattern) in cases.items():
            with self.subTest(case=name):
                report = canny_report()
                mutate(report)
                with self.assertRaisesRegex(BenchmarkInputError, pattern):
                    extract_metrics("canny", report)

    def test_report_must_be_an_object(self) -> None:
        for value in (None, [], "report"):
            with self.subTest(value=value):
                with self.assertRaisesRegex(BenchmarkInputError, "report: must be an object"):
                    extract_metrics("mask", value)

    def test_extraction_does_not_change_the_report(self) -> None:
        report = mask_report()
        snapshot = copy.deepcopy(report)
        extract_metrics("mask", report)
        self.assertEqual(report, snapshot)


@unittest.skipUnless(
    cv2 is not None and hasattr(cv2, "distanceTransform"),
    "NumPy and a complete OpenCV installation are required",
)
class CannyEvaluatorCompatibilityTests(unittest.TestCase):
    """Guards against the real evaluator's report shape drifting."""

    def _frames(self, column: int, count: int) -> "np.ndarray":
        frames = np.zeros((count, 64, 64, 3), dtype=np.uint8)
        frames[:, 8:56, column:] = 255
        return frames

    def test_real_evaluator_output_is_readable(self) -> None:
        from src.sketch_models.evaluate import evaluate

        report = evaluate(
            self._frames(20, 4),
            self._frames(40, 4),
            self._frames(21, 4),
            control_hw=(64, 64),
            tolerance=2,
        )
        self.assertEqual(set(report), set(canny_report()))
        values = extract_metrics("canny", report)
        self.assertGreater(values["edge_f1"]["controlled"], values["edge_f1"]["base"])
        self.assertLess(values["edge_chamfer"]["controlled"], values["edge_chamfer"]["base"])

    def test_real_one_frame_output_is_readable(self) -> None:
        from src.sketch_models.evaluate import evaluate

        report = evaluate(
            self._frames(20, 1), self._frames(40, 1), self._frames(21, 1), control_hw=(64, 64)
        )
        values = extract_metrics("canny", report)
        self.assertEqual(values["edge_f1"], {"controlled": None, "base": None})


class StrictJsonTests(unittest.TestCase):
    def setUp(self) -> None:
        self._temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self._temporary.cleanup)
        self.directory = Path(self._temporary.name)

    def _write(self, content: str | bytes) -> Path:
        path = self.directory / "input.json"
        if isinstance(content, bytes):
            path.write_bytes(content)
        else:
            path.write_text(content, encoding="utf-8")
        return path

    def test_returns_value_and_exact_bytes(self) -> None:
        path = self._write(b'{"a": 1}\n')
        value, raw = read_json_bytes(path)
        self.assertEqual(value, {"a": 1})
        self.assertEqual(raw, b'{"a": 1}\n')

    def test_bad_files_raise_benchmark_input_errors(self) -> None:
        cases = {
            "missing": (lambda: self.directory / "missing.json", "cannot read file"),
            "directory": (lambda: self.directory, "cannot read file"),
            "non-utf8": (lambda: self._write(b"\xff\xfe{}"), "cannot read file"),
            "empty": (lambda: self._write(""), "invalid JSON at line 1 column 1"),
            "truncated": (lambda: self._write('{"a": '), "invalid JSON"),
            "duplicate key": (
                lambda: self._write('{"frames": 1, "frames": 2}'),
                "duplicate JSON object key 'frames'",
            ),
            "nan": (lambda: self._write('{"a": NaN}'), "non-finite JSON number NaN"),
            "infinity": (
                lambda: self._write('{"a": -Infinity}'),
                "non-finite JSON number -Infinity",
            ),
            "deep nesting": (lambda: self._write("[" * 100_000), "invalid JSON"),
        }
        for name, (make_path, pattern) in cases.items():
            with self.subTest(case=name):
                path = make_path()
                with self.assertRaisesRegex(BenchmarkInputError, pattern) as raised:
                    read_json_bytes(path)
                self.assertIn(str(path), str(raised.exception))

    def test_error_is_a_value_error(self) -> None:
        self.assertTrue(issubclass(BenchmarkInputError, ValueError))


if __name__ == "__main__":
    unittest.main()
