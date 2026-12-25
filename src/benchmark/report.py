"""Build one benchmark report from per-video evaluation reports.

A ``benchmark-manifest-v1`` file lists the runs to include.  Each run points at
the JSON report written by a control's evaluator.  The runs are aggregated per
control across videos and seeds, checked against a ``benchmark-criteria-v1``
file, and written as ``benchmark_report.json`` and ``benchmark_report.md``.

This module runs no model and measures nothing itself.  The output contains no
timestamps, so the same inputs always produce the same files.

Usage::

    python -m src.benchmark.report --manifest runs.json --criteria criteria.json --output-dir out
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import os
import sys
from pathlib import Path
from typing import Any

from .aggregate import (
    BOOTSTRAP_CONFIDENCE,
    BOOTSTRAP_RESAMPLES,
    BOOTSTRAP_SEED,
    RunValue,
    aggregate_metric,
)
from .criteria import (
    FAIL,
    NOT_EVALUATED,
    PASS,
    evaluate_criteria,
    load_criteria,
    overall_status,
    require_exact_keys,
    require_nonempty_str,
)
from .metrics import (
    METRIC_REGISTRY,
    RUNTIME_METRIC,
    BenchmarkInputError,
    extract_metrics,
    metric_specs,
    read_json_bytes,
    require_number,
)


MANIFEST_SCHEMA_VERSION = "benchmark-manifest-v1"
REPORT_SCHEMA_VERSION = "benchmark-report-v1"
PARTITIONS = ("val", "test")
MANIFEST_KEYS = frozenset({"schema_version", "partition", "runs"})
RUN_REQUIRED_KEYS = frozenset({"video_id", "seed", "control", "report"})
RUN_OPTIONAL_KEYS = frozenset({RUNTIME_METRIC})

JSON_NAME = "benchmark_report.json"
MARKDOWN_NAME = "benchmark_report.md"


def _sha256(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def validate_manifest(document: Any) -> dict[str, Any]:
    """Validate a parsed manifest and return it."""

    document = require_exact_keys(document, MANIFEST_KEYS, "manifest")
    if document["schema_version"] != MANIFEST_SCHEMA_VERSION:
        raise BenchmarkInputError(
            f"schema_version: must be exactly {MANIFEST_SCHEMA_VERSION!r}"
        )
    if document["partition"] not in PARTITIONS:
        raise BenchmarkInputError(f"partition: must be one of {list(PARTITIONS)}")
    runs = document["runs"]
    if not isinstance(runs, list) or not runs:
        raise BenchmarkInputError("runs: must be a nonempty array")

    seen: set[tuple[str, str, int]] = set()
    for index, run in enumerate(runs):
        path = f"runs[{index}]"
        if not isinstance(run, dict):
            raise BenchmarkInputError(f"{path}: must be an object, got {type(run).__name__}")
        optional = RUN_OPTIONAL_KEYS.intersection(run)
        require_exact_keys(run, RUN_REQUIRED_KEYS | optional, path)
        video_id = require_nonempty_str(run["video_id"], f"{path}.video_id")
        require_nonempty_str(run["report"], f"{path}.report")
        seed = run["seed"]
        if type(seed) is not int or seed < 0:
            raise BenchmarkInputError(f"{path}.seed: must be a non-negative integer")
        control = run["control"]
        if not isinstance(control, str) or control not in METRIC_REGISTRY:
            raise BenchmarkInputError(
                f"{path}.control: no evaluator is registered for {control!r}; "
                f"available: {sorted(METRIC_REGISTRY)}"
            )
        if RUNTIME_METRIC in run:
            runtime = require_number(run[RUNTIME_METRIC], f"{path}.{RUNTIME_METRIC}")
            if runtime <= 0:
                raise BenchmarkInputError(f"{path}.{RUNTIME_METRIC}: must be positive")
        key = (control, video_id, seed)
        if key in seen:
            raise BenchmarkInputError(
                f"{path}: duplicate run for control {control!r}, "
                f"video {video_id!r}, seed {seed}"
            )
        seen.add(key)
    return document


def build_benchmark_report(
    manifest_path: str | os.PathLike[str],
    criteria_path: str | os.PathLike[str],
) -> dict[str, Any]:
    """Read the manifest, its reports and the criteria; return the report.

    Raises:
        BenchmarkInputError: if any input file is unreadable or malformed.
    """

    manifest_location = os.fspath(manifest_path)
    document, manifest_raw = read_json_bytes(manifest_location)
    try:
        manifest = validate_manifest(document)
    except BenchmarkInputError as error:
        raise BenchmarkInputError(f"{manifest_location}: {error}") from error
    criteria, criteria_raw = load_criteria(criteria_path)

    base_directory = Path(manifest_location).resolve().parent
    run_inputs: list[dict[str, Any]] = []
    values: dict[str, dict[str, list[RunValue]]] = {}
    run_counts: dict[str, dict[str, set[Any]]] = {}
    report_owners: dict[Path, int] = {}
    for index, run in enumerate(manifest["runs"]):
        control, video_id, seed = run["control"], run["video_id"], run["seed"]
        report_path = (base_directory / run["report"]).resolve()
        if report_path in report_owners:
            # One evaluator report describes one run; reusing it would invent
            # extra videos or perfectly repeatable seeds.
            raise BenchmarkInputError(
                f"{manifest_location}: runs[{index}].report: {run['report']!r} is "
                f"already used by runs[{report_owners[report_path]}]"
            )
        report_owners[report_path] = index
        report_location = str(report_path)
        report, report_raw = read_json_bytes(report_location)
        try:
            metrics = extract_metrics(control, report)
        except BenchmarkInputError as error:
            raise BenchmarkInputError(f"{report_location}: {error}") from error
        metrics[RUNTIME_METRIC] = {"controlled": run.get(RUNTIME_METRIC), "base": None}

        per_metric = values.setdefault(control, {})
        for name, pair in metrics.items():
            per_metric.setdefault(name, []).append(
                RunValue(video_id, seed, pair["controlled"], pair["base"])
            )
        counts = run_counts.setdefault(control, {"videos": set(), "seeds": set()})
        counts["videos"].add(video_id)
        counts["seeds"].add(seed)
        run_inputs.append(
            {
                "control": control,
                "video_id": video_id,
                "seed": seed,
                "report": run["report"],
                "report_sha256": _sha256(report_raw),
                "frames": report["frames"],
            }
        )

    controls: dict[str, Any] = {}
    for control in sorted(values):
        controls[control] = {
            "videos": len(run_counts[control]["videos"]),
            "runs": sum(item["control"] == control for item in run_inputs),
            "seeds": sorted(run_counts[control]["seeds"]),
            "metrics": {
                spec.name: aggregate_metric(spec, values[control][spec.name])
                for spec in metric_specs(control)
            },
        }

    results = evaluate_criteria(criteria, controls)
    return {
        "schema_version": REPORT_SCHEMA_VERSION,
        "partition": manifest["partition"],
        "status": overall_status(results),
        "summary": {
            "criteria": len(results),
            PASS: sum(result["status"] == PASS for result in results),
            FAIL: sum(result["status"] == FAIL for result in results),
            NOT_EVALUATED: sum(result["status"] == NOT_EVALUATED for result in results),
        },
        "criteria": results,
        "controls": controls,
        "settings": {
            "unit": "video (mean over seeds)",
            "bootstrap_resamples": BOOTSTRAP_RESAMPLES,
            "bootstrap_confidence": BOOTSTRAP_CONFIDENCE,
            "bootstrap_seed": BOOTSTRAP_SEED,
        },
        "inputs": {
            "manifest": {"path": manifest_location, "sha256": _sha256(manifest_raw)},
            "criteria": {"path": os.fspath(criteria_path), "sha256": _sha256(criteria_raw)},
            "runs": run_inputs,
        },
    }


def _number(value: Any) -> str:
    if value is None:
        return "n/a"
    # Four significant digits, so small values are not rounded away to zero.
    return f"{value:.4g}"


def _cell(text: str) -> str:
    return " ".join(text.split()).replace("|", "\\|")


def _table(header: list[str], rows: list[list[str]]) -> list[str]:
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines.extend("| " + " | ".join(_cell(cell) for cell in row) + " |" for row in rows)
    return lines


def _videos(section: dict[str, Any] | None) -> str:
    return "0" if section is None else str(section["videos"])


def render_markdown(report: dict[str, Any]) -> str:
    """Render the report as a Markdown document."""

    summary = report["summary"]
    lines = [
        "# Benchmark report",
        "",
        f"- Partition: `{report['partition']}`",
        f"- Overall status: **{report['status']}** "
        f"({summary[PASS]} passed, {summary[FAIL]} failed, "
        f"{summary[NOT_EVALUATED]} not evaluated, of {summary['criteria']})",
        f"- Manifest SHA-256: `{report['inputs']['manifest']['sha256']}`",
        f"- Criteria SHA-256: `{report['inputs']['criteria']['sha256']}`",
        "",
        "## Acceptance criteria",
        "",
    ]
    lines += _table(
        ["Criterion", "Control", "Check", "Value", "Videos", "Result"],
        [
            [
                result["id"],
                result["control"],
                f"{result['metric']} {result['statistic']} {result['op']} "
                f"{_number(result['threshold'])}",
                _number(result["value"]),
                f"{result['videos']} (min {result['min_videos']})",
                result["status"] + (f": {result['reason']}" if result["reason"] else ""),
            ]
            for result in report["criteria"]
        ],
    )

    for control, data in report["controls"].items():
        lines += [
            "",
            f"## Control: {control}",
            "",
            f"{data['videos']} videos, {data['runs']} runs, seeds {data['seeds']}.",
            "",
            "Delta is controlled minus base, signed so that positive means the "
            "controlled video is better. For metrics with no direction it is the "
            "plain difference. Each mean covers the videos that have that value; "
            "delta, its interval and the win rate cover only the paired videos.",
            "",
        ]
        rows = []
        for name, metric in data["metrics"].items():
            controlled, base = metric["controlled"], metric["base"]
            delta, spread = metric["delta"], metric["seed_spread"]
            if name == RUNTIME_METRIC and controlled is None:
                # Runtime is optional in the manifest.
                continue
            missing_base = metric["missing_base_runs"]
            rows.append(
                [
                    name,
                    metric["direction"],
                    _videos(controlled),
                    _number(None if controlled is None else controlled["mean"]),
                    _number(None if base is None else base["mean"]),
                    _videos(delta),
                    _number(None if delta is None else delta["mean"]),
                    "n/a"
                    if delta is None or delta["ci_low"] is None
                    else f"{_number(delta['ci_low'])} to {_number(delta['ci_high'])}",
                    _number(None if delta is None else delta["win_rate"]),
                    _number(None if spread is None else spread["mean_std"]),
                    f"{metric['missing_controlled_runs']} / "
                    f"{'n/a' if missing_base is None else missing_base}",
                ]
            )
        lines += _table(
            [
                "Metric",
                "Better",
                "Videos",
                "Controlled mean",
                "Base mean",
                "Paired videos",
                "Delta mean",
                f"Delta {int(BOOTSTRAP_CONFIDENCE * 100)}% interval",
                "Win rate",
                "Seed std",
                "Runs missing controlled / base",
            ],
            rows,
        )
    return "\n".join(lines) + "\n"


def write_benchmark_report(
    report: dict[str, Any],
    output_dir: str | os.PathLike[str],
) -> tuple[Path, Path]:
    """Write the JSON and Markdown files into a new directory."""

    directory = Path(output_dir)
    json_path = directory / JSON_NAME
    markdown_path = directory / MARKDOWN_NAME
    # Rendered before anything is created, and written as bytes so the files
    # are identical on every operating system.
    contents = {
        json_path: (json.dumps(report, indent=2) + "\n").encode("utf-8"),
        markdown_path: render_markdown(report).encode("utf-8"),
    }
    if directory.is_dir():
        raise BenchmarkInputError(
            f"{directory}: output directory already exists; choose a new one"
        )
    try:
        directory.mkdir(parents=True)
    except OSError as error:
        raise BenchmarkInputError(f"{directory}: cannot create directory: {error}") from error
    try:
        for path, content in contents.items():
            path.write_bytes(content)
    except OSError as error:
        # Leave no half-written report behind.
        with contextlib.suppress(OSError):
            for path in contents:
                path.unlink(missing_ok=True)
            directory.rmdir()
        raise BenchmarkInputError(f"{directory}: cannot write report: {error}") from error
    return json_path, markdown_path


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Aggregate per-video evaluation reports and check acceptance criteria."
    )
    parser.add_argument("--manifest", required=True, help="benchmark-manifest-v1 JSON file")
    parser.add_argument("--criteria", required=True, help="benchmark-criteria-v1 JSON file")
    parser.add_argument("--output-dir", required=True, help="new directory for the report")
    return parser


def main(argv: list[str] | None = None) -> int:
    """Return 0 if every criterion passed, 1 otherwise, 2 if no report was written."""

    args = build_parser().parse_args(argv)
    try:
        report = build_benchmark_report(args.manifest, args.criteria)
        json_path, markdown_path = write_benchmark_report(report, args.output_dir)
    except BenchmarkInputError as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 2
    summary = report["summary"]
    print(
        f"{report['status'].upper()}: {summary[PASS]} passed, {summary[FAIL]} failed, "
        f"{summary[NOT_EVALUATED]} not evaluated"
    )
    print(f"Wrote {json_path} and {markdown_path}")
    return 0 if report["status"] == PASS else 1


if __name__ == "__main__":
    sys.exit(main())
