# Benchmark report and acceptance check

`src/benchmark` combines the per-video evaluation reports into one benchmark
report and checks it against declared acceptance criteria. It runs no model,
needs no GPU, and uses only the Python standard library.

The existing evaluators each compare one reference/base/controlled video triple
and write one JSON report:

- Canny: `python -m src.sketch_models.evaluate ... --output report.json`
- Semantic mask: `python -m src.mask_models.evaluate ... --output report.json`

This tool reads many of those reports. It does not change their format.

## Run it

From the repository root:

```bash
python -m src.benchmark.report \
  --manifest /path/to/manifest.json \
  --criteria /path/to/criteria.json \
  --output-dir /path/to/new-report-directory
```

The output directory must not exist yet. The command writes
`benchmark_report.json` and `benchmark_report.md` into it.

| Exit code | Meaning |
|---|---|
| 0 | Every criterion passed |
| 1 | At least one criterion failed or could not be evaluated. The report is still written. |
| 2 | An input was unreadable or malformed, or the report could not be written. No report is left behind. |

## Manifest (`benchmark-manifest-v1`)

The manifest lists the runs to include. One run is one video generated with one
seed and evaluated for one control.

```json
{
  "schema_version": "benchmark-manifest-v1",
  "partition": "val",
  "runs": [
    {"video_id": "02", "seed": 42, "control": "canny",
     "report": "canny/02_seed42.json", "runtime_seconds": 512.3},
    {"video_id": "02", "seed": 43, "control": "canny",
     "report": "canny/02_seed43.json"}
  ]
}
```

- `partition` is `val` or `test`. Use `val` for development decisions and keep
  `test` for the final assessment. The tool records the value; it cannot verify
  split membership.
- `control` is `canny` or `mask`. Depth, pose and motion have no evaluator yet
  and are rejected.
- `report` is the evaluator's JSON file. A relative path is resolved against the
  manifest's directory; write it with forward slashes so it works on every
  system. Each report file may back only one run.
- `video_id` is compared exactly, so `"02"` and `"2"` are different videos.
- `runtime_seconds` is optional. The inference runners do not record it today,
  so supply it only when it was measured.
- A `(control, video_id, seed)` combination may appear once. Unknown fields are
  rejected.

## Metrics

Adherence is read from frames 1 onward, because frame 0 is the reference image
and both evaluators report it separately.

| Control | Metric | Better | Read from the evaluator report |
|---|---|---|---|
| canny | `edge_f1` | higher | `edge_adherence.*_frames_1_plus.aggregate.f1` |
| canny | `edge_chamfer` | lower | `edge_adherence.*_frames_1_plus.aggregate.symmetric_chamfer` |
| mask | `macro_iou` | higher | `frames_1_plus.*.macro_iou_present` |
| mask | `pixel_agreement` | higher | `frames_1_plus.*.pixel_agreement` |
| mask | `boundary_f1` | higher | `frames_1_plus.*_boundary_f1` |
| mask | `boundary_chamfer` | lower | `frames_1_plus.*_boundary_chamfer` |
| mask | `semantic_temporal_agreement` | none | `semantic_temporal_agreement.*` |
| both | `temporal_mad` | none | `video_health.*.temporal_mad` |
| both | `control_effect_mad` | none | `base_controlled_pixel_mad.frames_1_plus` |
| both | `runtime_seconds` | lower | the manifest's `runtime_seconds` |

`*` stands for `controlled` and `base`. `control_effect_mad` and
`runtime_seconds` have no base value. "none" marks descriptive values where
neither direction is an improvement by itself.

Missing measurements:

- A `null` value is a missing measurement. The report counts the runs that lack
  a controlled value and the runs that lack a base value.
- A one-frame clip has no frames 1 onward, so those metrics are missing for it.
  The mask evaluator fills that section with frame-0 numbers for a one-frame
  clip; they are ignored.
- A missing key, or a `null` in place of a whole section, is an error, so a
  changed or damaged evaluator report fails loudly.

The definitions live in `METRIC_REGISTRY` in `src/benchmark/metrics.py`; a new
evaluator needs only a new entry there.

## How values are combined

- **The video is the unit.** A video's value is the mean over its seeds. Extra
  seeds make that video's value steadier; they do not count as extra videos.
- **Summary:** number of videos, mean, sample standard deviation, median,
  minimum and maximum, for base and controlled. Each covers the videos that have
  that value.
- **Delta:** controlled minus base for each video. For lower-is-better metrics
  the sign is flipped, so a positive delta always means the controlled video is
  better. Metrics with no direction keep the plain difference. Only runs with
  both values are paired, so when values are missing the delta can cover fewer
  videos than the means, and need not equal their difference. The report shows
  the paired count.
- **Delta interval:** a 95% percentile bootstrap interval for the mean delta,
  resampling videos 2000 times with a fixed random seed. It needs at least two
  videos.
- **Win rate:** the share of videos with a positive delta. Ties are not wins.
- **Seed spread:** for videos with two or more seeds, the standard deviation of
  the controlled value across seeds, averaged over those videos. This is the
  repeat-run check.

The output has no timestamps and the bootstrap is seeded, so rerunning the same
command on the same inputs gives identical files. The JSON records the manifest
and criteria paths as they were typed.

## Criteria (`benchmark-criteria-v1`)

Each criterion compares one statistic of one metric with a threshold:

```json
{"id": "canny-edge-f1-improves-over-base", "control": "canny",
 "metric": "edge_f1", "statistic": "delta_ci_low", "op": ">",
 "threshold": 0.0, "min_videos": 20}
```

| Statistic | Meaning | Videos counted for `min_videos` |
|---|---|---|
| `controlled_mean` | Mean controlled value | Videos with a controlled value |
| `base_mean` | Mean base value | Videos with a base value |
| `delta_mean` | Mean delta | Videos with both values |
| `delta_ci_low`, `delta_ci_high` | Ends of the delta interval | Videos with both values |
| `win_rate` | Share of videos where controlled is better | Videos with both values |
| `seed_std_mean` | Mean seed spread | Videos with two or more seeds |

`op` is one of `>`, `>=`, `<`, `<=`. For a runtime budget, use the metric
`runtime_seconds` with the statistic `controlled_mean`.

Each criterion ends in one of three results:

- `pass` or `fail`: the comparison was made.
- `not_evaluated`: fewer than `min_videos` videos were measured, the manifest
  has no runs for that control, or the statistic does not exist for that metric.
  This is never counted as a pass.

The overall status is `pass` only when every criterion passed, `fail` when any
failed, and `incomplete` otherwise.

[`example_criteria.json`](example_criteria.json) shows the format. **Its
thresholds are placeholders, not agreed project values.** This tool chooses no
threshold; the acceptance criteria are a project decision recorded in the
criteria file.

## What the report contains

`benchmark_report.json` holds, in order: the overall status and counts, each
criterion with its measured value and result, the aggregates for every control
and metric, the bootstrap settings, and the inputs. The inputs section records
the SHA-256 of the manifest, the criteria file and every evaluator report, so a
report can be tied to the exact files it was built from.
`benchmark_report.md` shows the same criteria and aggregates as tables.

## Limits

- It aggregates what the evaluators measured. It does not judge visual quality,
  and an evaluator or extractor error flows straight into the numbers.
- It has not yet been run on real evaluator reports from the server. The Canny
  report format is tested against the real evaluator code. The mask format is
  mirrored from `src/mask_models/evaluate.py`, because that evaluator needs
  SegFormer weights.
- Hashes show which files were used. They do not prove that the listed videos
  belong to the stated partition, or that the manifest covers the whole
  partition.
- **Chamfer metrics skip total failures.** Both evaluators report no chamfer
  distance for a frame with no edges or boundaries, and average only the frames
  that have one. A controlled video that loses its edges entirely gets F1 = 0
  but no chamfer value, so it drops out of the chamfer mean. Do not accept on
  `edge_chamfer` or `boundary_chamfer` alone; pair it with the F1 metric.
- **The delta interval is too narrow for small samples.** With two or three
  videos its lower end is simply the smallest delta. Use `delta_ci_low` and
  `delta_ci_high` only with a `min_videos` of about 20 or more.
- Values are not range-checked. An evaluator bug that writes an F1 of 7 is
  aggregated as written.

## Tests

```bash
python -m unittest discover -s tests -p 'test_benchmark_*.py' -v
```

Two tests run the real Canny evaluator and are skipped when NumPy or OpenCV is
not installed.
