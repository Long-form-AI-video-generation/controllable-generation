"""Benchmark aggregation and acceptance checks. Importing this loads no models."""

from __future__ import annotations

from typing import Any

__all__ = [
    "BenchmarkInputError",
    "build_benchmark_report",
    "write_benchmark_report",
]


def __getattr__(name: str) -> Any:
    # Imported lazily so ``python -m src.benchmark.report`` does not load the
    # module twice.
    if name in __all__:
        from . import report

        return getattr(report, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
