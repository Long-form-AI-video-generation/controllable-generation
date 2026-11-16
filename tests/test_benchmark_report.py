"""End-to-end tests for building and writing a benchmark report."""

from __future__ import annotations

import contextlib
import hashlib
import io
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any
from unittest import mock

from src.benchmark import BenchmarkInputError, build_benchmark_report, write_benchmark_report
from src.benchmark.report import (
    JSON_NAME,
    MARKDOWN_NAME,
    main,
    render_markdown,
    validate_manifest,
)


REPO_ROOT = Path(__file__).resolve().parents[1]


def _canny_report(base_f1: float, controlled_f1: float) -> dict[str, Any]:
    def sequence(f1: float) -> dict[str, Any]:
        return {"aggregate": {"f1": f1, "symmetric_chamfer": 10.0 * (1.0 - f1)}}

    return {
        "frames": 5,
        "edge_adherence": {
            "base_frames_1_plus": sequence(base_f1),
            "controlled_frames_1_plus": sequence(controlled_f1),
        },
        "video_health": {
            "base": {"temporal_mad": 4.0},
            "controlled": {"temporal_mad": 5.0},
        },
        "base_controlled_pixel_mad": {"frames_1_plus": 9.0},
    }


def _mask_report(base_iou: float, controlled_iou: float) -> dict[str, Any]:
    return {
        "frames": 5,
        "frames_1_plus": {
            "base": {"pixel_agreement": base_iou, "macro_iou_present": base_iou},
            "controlled": {"pixel_agreement": controlled_iou, "macro_iou_present": controlled_iou},
            "base_boundary_f1": base_iou,
            "controlled_boundary_f1": controlled_iou,
            "base_boundary_chamfer": 9.0,
            "controlled_boundary_chamfer": 4.0,
        },
        "semantic_temporal_agreement": {"base": 0.9, "controlled": 0.92},
        "video_health": {
            "base": {"temporal_mad": 4.0},
            "controlled": {"temporal_mad": 5.0},
        },
        "base_controlled_pixel_mad": {"frames_1_plus": 9.0},
    }


def _criterion(identifier: str, **overrides: Any) -> dict[str, Any]:
    criterion = {
        "id": identifier,
        "control": "canny",
        "metric": "edge_f1",
        "statistic": "delta_mean",
        "op": ">",
        "threshold": 0.0,
        "min_videos": 3,
    }
    criterion.update(overrides)
    return criterion


class _BenchmarkCase(unittest.TestCase):
    """Writes a small benchmark: three Canny videos (v1 has two seeds), two mask videos."""

    def setUp(self) -> None:
        self._temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self._temporary.cleanup)
        self.directory = Path(self._temporary.name)
        self.output = self.directory / "out"
        self.runs: list[dict[str, Any]] = []
        self._add("canny", "v1", 0, _canny_report(0.4, 0.6), runtime_seconds=500.0)
        self._add("canny", "v1", 1, _canny_report(0.4, 0.8), runtime_seconds=520.0)
        self._add("canny", "v2", 0, _canny_report(0.5, 0.5), runtime_seconds=480.0)
        self._add("canny", "v3", 0, _canny_report(0.3, 0.6))
        self._add("mask", "v1", 0, _mask_report(0.25, 0.5))
        self._add("mask", "v2", 0, _mask_report(0.5, 0.75))
        self.manifest = self._write_manifest()
        self.criteria = self._write_criteria(_criterion("canny-f1-improves"))

    def _write_json(self, name: str, value: Any) -> Path:
        path = self.directory / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(json.dumps(value, indent=2).encode("utf-8"))
        return path

    def _add(self, control: str, video_id: str, seed: int, report: Any, **extra: Any) -> None:
        name = f"{control}/{video_id}_seed{seed}.json"
        self._write_json(name, report)
        self.runs.append(
            {"video_id": video_id, "seed": seed, "control": control, "report": name, **extra}
        )

    def _write_manifest(self, **overrides: Any) -> Path:
        document = {
            "schema_version": "benchmark-manifest-v1",
            "partition": "val",
            "runs": self.runs,
        }
        document.update(overrides)
        return self._write_json("manifest.json", document)

    def _write_criteria(self, *criteria: dict[str, Any]) -> Path:
        return self._write_json(
            "criteria.json",
            {"schema_version": "benchmark-criteria-v1", "criteria": list(criteria)},
        )

    def _run_cli(self, *arguments: str) -> tuple[int, str, str]:
        argv = list(arguments) or [
            "--manifest", str(self.manifest),
            "--criteria", str(self.criteria),
            "--output-dir", str(self.output),
        ]
        stdout, stderr = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
            code = main(argv)
        return code, stdout.getvalue(), stderr.getvalue()


class BuildReportTests(_BenchmarkCase):
    def test_aggregates_match_hand_computed_values(self) -> None:
        report = build_benchmark_report(self.manifest, self.criteria)
        self.assertEqual(report["schema_version"], "benchmark-report-v1")
        self.assertEqual(report["partition"], "val")
        self.assertEqual(list(report["controls"]), ["canny", "mask"])

        canny = report["controls"]["canny"]
        self.assertEqual((canny["videos"], canny["runs"], canny["seeds"]), (3, 4, [0, 1]))
        f1 = canny["metrics"]["edge_f1"]
        self.assertAlmostEqual(f1["controlled"]["mean"], 0.6)
        self.assertAlmostEqual(f1["base"]["mean"], 0.4)
        self.assertAlmostEqual(f1["delta"]["mean"], 0.2)
        self.assertAlmostEqual(f1["delta"]["win_rate"], 2.0 / 3.0)
        self.assertEqual(f1["seed_spread"]["videos"], 1)

        # Chamfer is 10 * (1 - f1) and lower is better, so its improvement is 10x.
        chamfer = canny["metrics"]["edge_chamfer"]
        self.assertAlmostEqual(chamfer["delta"]["mean"], 2.0)
        self.assertAlmostEqual(chamfer["controlled"]["mean"], 4.0)

        runtime = canny["metrics"]["runtime_seconds"]
        self.assertEqual(runtime["controlled"]["videos"], 2)
        self.assertAlmostEqual(runtime["controlled"]["mean"], 495.0)
        self.assertEqual(runtime["missing_controlled_runs"], 1)

        mask = report["controls"]["mask"]
        self.assertEqual((mask["videos"], mask["runs"], mask["seeds"]), (2, 2, [0]))
        self.assertAlmostEqual(mask["metrics"]["macro_iou"]["delta"]["mean"], 0.25)
        self.assertIsNone(mask["metrics"]["runtime_seconds"]["controlled"])

    def test_criteria_results_and_status(self) -> None:
        self.criteria = self._write_criteria(
            _criterion("passes"),
            _criterion("fails", threshold=0.5),
            _criterion("too-few", control="mask", metric="macro_iou"),
        )
        report = build_benchmark_report(self.manifest, self.criteria)
        self.assertEqual(
            [result["status"] for result in report["criteria"]],
            ["pass", "fail", "not_evaluated"],
        )
        self.assertEqual(
            report["summary"],
            {"criteria": 3, "pass": 1, "fail": 1, "not_evaluated": 1},
        )
        self.assertEqual(report["status"], "fail")

    def test_inputs_record_exact_file_hashes(self) -> None:
        report = build_benchmark_report(self.manifest, self.criteria)
        inputs = report["inputs"]

        def digest(path: Path) -> str:
            return hashlib.sha256(path.read_bytes()).hexdigest()

        self.assertEqual(inputs["manifest"]["sha256"], digest(self.manifest))
        self.assertEqual(inputs["criteria"]["sha256"], digest(self.criteria))
        self.assertEqual(len(inputs["runs"]), 6)
        for run in inputs["runs"]:
            self.assertEqual(run["report_sha256"], digest(self.directory / run["report"]))
            self.assertEqual(run["frames"], 5)

    def test_report_is_deterministic_and_json_serializable(self) -> None:
        first = build_benchmark_report(self.manifest, self.criteria)
        second = build_benchmark_report(self.manifest, self.criteria)
        self.assertEqual(json.dumps(first), json.dumps(second))

    def test_run_order_in_the_manifest_does_not_change_the_numbers(self) -> None:
        expected = build_benchmark_report(self.manifest, self.criteria)
        self.runs.reverse()
        self._write_manifest()
        reordered = build_benchmark_report(self.manifest, self.criteria)
        self.assertEqual(reordered["controls"], expected["controls"])
        self.assertEqual(reordered["criteria"], expected["criteria"])

    def test_report_paths_resolve_relative_to_the_manifest(self) -> None:
        nested = self.directory / "elsewhere" / "deep"
        nested.mkdir(parents=True)
        manifest = nested / "manifest.json"
        runs = [{**run, "report": "../../" + run["report"]} for run in self.runs]
        manifest.write_text(
            json.dumps({"schema_version": "benchmark-manifest-v1", "partition": "test", "runs": runs}),
            encoding="utf-8",
        )
        report = build_benchmark_report(manifest, self.criteria)
        self.assertEqual(report["partition"], "test")
        self.assertEqual(report["controls"]["canny"]["videos"], 3)


class ManifestValidationTests(_BenchmarkCase):
    def _rejected(self, pattern: str) -> None:
        with self.assertRaisesRegex(BenchmarkInputError, pattern) as raised:
            build_benchmark_report(self.manifest, self.criteria)
        self.assertIn(str(self.manifest), str(raised.exception))

    def test_malformed_manifests_are_rejected(self) -> None:
        cases: dict[str, tuple[dict[str, Any], str]] = {
            "wrong version": (
                {"schema_version": "benchmark-manifest-v2"},
                "schema_version: must be exactly",
            ),
            "train partition": ({"partition": "train"}, "partition: must be one of"),
            "empty runs": ({"runs": []}, "runs: must be a nonempty array"),
            "runs not a list": ({"runs": {}}, "runs: must be a nonempty array"),
            "unknown field": ({"notes": "x"}, r"manifest: unknown fields \['notes'\]"),
        }
        for name, (overrides, pattern) in cases.items():
            with self.subTest(case=name):
                self._write_manifest(**overrides)
                self._rejected(pattern)

    def test_malformed_runs_are_rejected(self) -> None:
        cases: dict[str, tuple[dict[str, Any], str]] = {
            "empty video id": ({"video_id": ""}, r"runs\[0\]\.video_id: must be a nonempty string"),
            "numeric video id": ({"video_id": 2}, r"runs\[0\]\.video_id: must be a nonempty string"),
            "negative seed": ({"seed": -1}, r"runs\[0\]\.seed: must be a non-negative integer"),
            "boolean seed": ({"seed": True}, r"runs\[0\]\.seed: must be a non-negative integer"),
            "float seed": ({"seed": 0.0}, r"runs\[0\]\.seed: must be a non-negative integer"),
            "depth control": (
                {"control": "depth"},
                r"runs\[0\]\.control: no evaluator is registered for 'depth'",
            ),
            "empty report path": ({"report": ""}, r"runs\[0\]\.report: must be a nonempty string"),
            "zero runtime": ({"runtime_seconds": 0}, r"runs\[0\]\.runtime_seconds: must be positive"),
            "string runtime": (
                {"runtime_seconds": "500"},
                r"runs\[0\]\.runtime_seconds: must be a number",
            ),
            "unknown field": ({"strength": 0.5}, r"runs\[0\]: unknown fields \['strength'\]"),
        }
        for name, (overrides, pattern) in cases.items():
            with self.subTest(case=name):
                self._write_manifest(runs=[{**self.runs[0], **overrides}, *self.runs[1:]])
                self._rejected(pattern)

    def test_missing_field_and_non_object_run_are_rejected(self) -> None:
        incomplete = {key: value for key, value in self.runs[0].items() if key != "seed"}
        self._write_manifest(runs=[incomplete])
        self._rejected(r"runs\[0\]: missing required fields \['seed'\]")
        self._write_manifest(runs=["canny/v1_seed0.json"])
        self._rejected(r"runs\[0\]: must be an object")

    def test_duplicate_runs_are_rejected(self) -> None:
        self._write_manifest(runs=[*self.runs, dict(self.runs[1])])
        self._rejected(r"runs\[6\]: duplicate run for control 'canny', video 'v1', seed 1")

    def test_one_report_file_cannot_back_two_runs(self) -> None:
        shared = self.runs[0]["report"]
        cases = {
            "another seed": {**self.runs[1], "report": shared},
            "another video": {**self.runs[2], "report": "./" + shared},
            "another control": {**self.runs[4], "report": "canny/../" + shared},
        }
        for name, run in cases.items():
            with self.subTest(case=name):
                self._write_manifest(runs=[self.runs[0], run])
                self._rejected(r"runs\[1\]\.report: .* is already used by runs\[0\]")

    def test_numbers_too_large_to_use_are_input_errors(self) -> None:
        huge = 10**400
        self._write_manifest(runs=[{**self.runs[0], "runtime_seconds": huge}, *self.runs[1:]])
        self._rejected(r"runs\[0\]\.runtime_seconds: integer is too large")
        self._write_manifest()

        self._write_criteria(_criterion("huge", threshold=huge))
        code, _, stderr = self._run_cli()
        self.assertEqual(code, 2)
        self.assertIn("criteria[0].threshold: integer is too large", stderr)
        self.assertFalse(self.output.exists())
        self._write_criteria(_criterion("canny-f1-improves"))

        report = _canny_report(0.4, 0.6)
        report["video_health"]["controlled"]["temporal_mad"] = huge
        (self.directory / self.runs[0]["report"]).write_text(json.dumps(report), encoding="utf-8")
        with self.assertRaisesRegex(BenchmarkInputError, "temporal_mad: integer is too large"):
            build_benchmark_report(self.manifest, self.criteria)

    def test_same_video_and_seed_under_two_controls_is_allowed(self) -> None:
        validate_manifest(
            {"schema_version": "benchmark-manifest-v1", "partition": "val", "runs": self.runs}
        )

    def test_report_file_problems_name_the_report(self) -> None:
        target = self.directory / self.runs[2]["report"]
        cases = {
            "malformed report": (
                lambda: target.write_text(json.dumps({"frames": 5}), encoding="utf-8"),
                "edge_adherence: missing from the evaluation report",
            ),
            "duplicate keys": (
                lambda: target.write_text('{"frames": 5, "frames": 6}', encoding="utf-8"),
                "duplicate JSON object key 'frames'",
            ),
            "wrong control's report": (
                lambda: target.write_text(json.dumps(_mask_report(0.2, 0.4)), encoding="utf-8"),
                "edge_adherence: missing from the evaluation report",
            ),
            "missing file": (target.unlink, "cannot read file"),
        }
        for name, (damage, pattern) in cases.items():
            with self.subTest(case=name):
                damage()
                with self.assertRaisesRegex(BenchmarkInputError, pattern) as raised:
                    build_benchmark_report(self.manifest, self.criteria)
                self.assertIn("v2_seed0.json", str(raised.exception))

    def test_criteria_file_problems_name_the_criteria_file(self) -> None:
        self._write_criteria(_criterion("bad", statistic="p_value"))
        with self.assertRaisesRegex(BenchmarkInputError, r"criteria\[0\]\.statistic") as raised:
            build_benchmark_report(self.manifest, self.criteria)
        self.assertIn(str(self.criteria), str(raised.exception))


class WriteAndRenderTests(_BenchmarkCase):
    def test_written_files_match_the_report(self) -> None:
        report = build_benchmark_report(self.manifest, self.criteria)
        json_path, markdown_path = write_benchmark_report(report, self.output)
        self.assertEqual((json_path.name, markdown_path.name), (JSON_NAME, MARKDOWN_NAME))
        self.assertEqual(json.loads(json_path.read_text(encoding="utf-8")), report)
        self.assertEqual(markdown_path.read_text(encoding="utf-8"), render_markdown(report))
        self.assertNotIn(b"\r", json_path.read_bytes() + markdown_path.read_bytes())

    def test_existing_output_directory_is_refused(self) -> None:
        report = build_benchmark_report(self.manifest, self.criteria)
        self.output.mkdir()
        with self.assertRaisesRegex(BenchmarkInputError, "output directory already exists"):
            write_benchmark_report(report, self.output)
        self.assertEqual(list(self.output.iterdir()), [])

    def test_markdown_shows_criteria_and_each_control(self) -> None:
        self.criteria = self._write_criteria(
            _criterion("passes"),
            _criterion("too-few", control="mask", metric="macro_iou"),
        )
        text = render_markdown(build_benchmark_report(self.manifest, self.criteria))
        self.assertIn("Overall status: **incomplete** (1 passed, 0 failed, 1 not evaluated, of 2)", text)
        self.assertIn("| passes | canny | edge_f1 delta_mean > 0 | 0.2 | 3 (min 3) | pass |", text)
        self.assertIn("not_evaluated: 2 videos measured; 3 required", text)
        self.assertIn("## Control: canny", text)
        self.assertIn("## Control: mask", text)
        self.assertIn("3 videos, 4 runs, seeds [0, 1].", text)
        self.assertIn(
            "| edge_f1 | higher | 3 | 0.6 | 0.4 | 3 | 0.2 | 0 to 0.3 | 0.6667 | 0.1414 | 0 / 0 |",
            text,
        )
        self.assertIn(
            "| runtime_seconds | lower | 2 | 495 | n/a | 0 | n/a | n/a | n/a | 14.14 | 1 / n/a |",
            text,
        )
        # Mask runs recorded no runtime, so that row is left out.
        mask_section = text.split("## Control: mask")[1]
        self.assertNotIn("runtime_seconds", mask_section)
        for line in text.splitlines():
            if line.startswith("|"):
                self.assertTrue(line.endswith("|"), line)

    def test_markdown_shows_unpaired_and_unmeasured_metrics(self) -> None:
        # v2's base clip has no edges, so the evaluator reports no base chamfer.
        target = self.directory / self.runs[2]["report"]
        report = _canny_report(0.5, 0.5)
        report["edge_adherence"]["base_frames_1_plus"]["aggregate"]["symmetric_chamfer"] = None
        target.write_text(json.dumps(report), encoding="utf-8")
        text = render_markdown(build_benchmark_report(self.manifest, self.criteria))
        # Three videos have a controlled value, but only two can be compared.
        self.assertIn("| edge_chamfer | lower | 3 | 4 | 6.5 | 2 | 3 |", text)
        self.assertIn("| 0 / 1 |", text)

        for run in self.runs[:4]:
            one_frame = _canny_report(0.4, 0.6)
            one_frame["frames"] = 1
            (self.directory / run["report"]).write_text(json.dumps(one_frame), encoding="utf-8")
        text = render_markdown(build_benchmark_report(self.manifest, self.criteria))
        self.assertIn("| edge_f1 | higher | 0 | n/a | n/a | 0 | n/a | n/a | n/a | n/a | 4 / 4 |", text)

    def test_markdown_escapes_table_characters_in_criterion_ids(self) -> None:
        self.criteria = self._write_criteria(_criterion("a|b\nc"))
        text = render_markdown(build_benchmark_report(self.manifest, self.criteria))
        self.assertIn("| a\\|b c | canny |", text)

    def test_write_failure_leaves_no_partial_report(self) -> None:
        report = build_benchmark_report(self.manifest, self.criteria)
        original = Path.write_bytes

        def fail_on_markdown(path: Path, data: bytes) -> int:
            if path.name == MARKDOWN_NAME:
                raise OSError(28, "No space left on device")
            return original(path, data)

        with mock.patch.object(Path, "write_bytes", fail_on_markdown):
            with self.assertRaisesRegex(BenchmarkInputError, "cannot write report"):
                write_benchmark_report(report, self.output)
        self.assertFalse(self.output.exists())

    def test_output_path_blocked_by_a_file_is_an_error(self) -> None:
        report = build_benchmark_report(self.manifest, self.criteria)
        blocker = self.directory / "blocker"
        blocker.write_text("x", encoding="utf-8")
        for target in (blocker, blocker / "sub"):
            with self.subTest(target=target.name):
                with self.assertRaisesRegex(BenchmarkInputError, "cannot create directory"):
                    write_benchmark_report(report, target)

    def test_same_command_writes_identical_bytes(self) -> None:
        first = write_benchmark_report(
            build_benchmark_report(self.manifest, self.criteria), self.directory / "one"
        )
        second = write_benchmark_report(
            build_benchmark_report(self.manifest, self.criteria), self.directory / "two"
        )
        for a, b in zip(first, second):
            self.assertEqual(a.read_bytes(), b.read_bytes())


class CommandLineTests(_BenchmarkCase):
    def test_all_criteria_passing_exits_zero(self) -> None:
        code, stdout, stderr = self._run_cli()
        self.assertEqual((code, stderr), (0, ""))
        self.assertIn("PASS: 1 passed, 0 failed, 0 not evaluated", stdout)
        self.assertTrue((self.output / JSON_NAME).is_file())
        self.assertTrue((self.output / MARKDOWN_NAME).is_file())

    def test_failed_criterion_exits_one_and_still_writes_the_report(self) -> None:
        self.criteria = self._write_criteria(_criterion("fails", threshold=0.5))
        code, stdout, _ = self._run_cli()
        self.assertEqual(code, 1)
        self.assertIn("FAIL: 0 passed, 1 failed, 0 not evaluated", stdout)
        self.assertEqual(
            json.loads((self.output / JSON_NAME).read_text(encoding="utf-8"))["status"], "fail"
        )

    def test_not_evaluated_criterion_exits_one(self) -> None:
        self.criteria = self._write_criteria(_criterion("too-few", min_videos=50))
        code, stdout, _ = self._run_cli()
        self.assertEqual(code, 1)
        self.assertIn("INCOMPLETE: 0 passed, 0 failed, 1 not evaluated", stdout)

    def test_input_errors_exit_two_and_write_nothing(self) -> None:
        (self.directory / self.runs[0]["report"]).unlink()
        code, stdout, stderr = self._run_cli()
        self.assertEqual((code, stdout), (2, ""))
        self.assertIn("ERROR:", stderr)
        self.assertIn("cannot read file", stderr)
        self.assertFalse(self.output.exists())

    def test_existing_output_directory_exits_two(self) -> None:
        self.output.mkdir()
        code, _, stderr = self._run_cli()
        self.assertEqual(code, 2)
        self.assertIn("output directory already exists", stderr)

    def test_missing_arguments_are_a_usage_error(self) -> None:
        with contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit) as raised:
                main(["--manifest", str(self.manifest)])
        self.assertEqual(raised.exception.code, 2)


class PackageTests(unittest.TestCase):
    def test_package_does_not_import_model_libraries(self) -> None:
        # A fresh interpreter, so modules imported by other tests do not count.
        script = (
            "import sys, src.benchmark, src.benchmark.report; "
            "print(sorted({'torch', 'numpy', 'cv2'} & set(sys.modules)))"
        )
        result = subprocess.run(
            [sys.executable, "-c", script],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            check=True,
        )
        self.assertEqual(result.stdout.strip(), "[]")

    def test_module_runs_without_a_double_import_warning(self) -> None:
        result = subprocess.run(
            [sys.executable, "-W", "error", "-m", "src.benchmark.report", "--help"],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("--manifest", result.stdout)

    def test_unknown_attribute_raises(self) -> None:
        import src.benchmark as package

        with self.assertRaises(AttributeError):
            package.not_a_name  # noqa: B018


if __name__ == "__main__":
    unittest.main()
