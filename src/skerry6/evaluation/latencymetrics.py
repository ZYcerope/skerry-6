from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np


def _percentile(ordered: np.ndarray, percentile_value: float) -> float:
    if ordered.size == 1:
        return float(ordered[0])
    index = (percentile_value / 100.0) * (ordered.size - 1)
    lower = int(np.floor(index))
    upper = int(np.ceil(index))
    if lower == upper:
        return float(ordered[lower])
    fraction = index - lower
    return float(ordered[lower] * (1.0 - fraction) + ordered[upper] * fraction)


def summarize_latency(
    samples_ms: Sequence[float],
    *,
    warmup: int = 0,
    stage_timings: Sequence[dict[str, float]] | None = None,
    unit: str = "ms",
) -> dict[str, Any]:
    values = np.asarray(list(samples_ms), dtype=np.float64)
    if values.ndim != 1 or values.size == 0:
        raise ValueError("latency samples must be a non-empty one-dimensional sequence")
    if not np.all(np.isfinite(values)) or np.any(values < 0):
        raise ValueError("latency samples must be finite and non-negative")
    if warmup < 0:
        raise ValueError("warmup must be non-negative")
    ordered = np.sort(values)
    summary = {
        "unit": unit,
        "sample_count": int(values.size),
        "warmup_count": int(warmup),
        "min": round(float(ordered[0]), 6),
        "p50": round(_percentile(ordered, 50.0), 6),
        "p90": round(_percentile(ordered, 90.0), 6),
        "p95": round(_percentile(ordered, 95.0), 6),
        "p99": round(_percentile(ordered, 99.0), 6),
        "max": round(float(ordered[-1]), 6),
        "mean": round(float(np.mean(ordered)), 6),
        "std": round(float(np.std(ordered)), 6),
        "all_samples": [round(float(v), 6) for v in values],
    }
    if stage_timings:
        buckets: dict[str, list[float]] = {}
        for record in stage_timings:
            for name, elapsed in record.items():
                buckets.setdefault(name, []).append(float(elapsed))
        stage_summary: dict[str, Any] = {}
        for name, entries in buckets.items():
            stage_values = np.sort(np.asarray(entries, dtype=np.float64))
            stage_summary[name] = {
                "sample_count": int(stage_values.size),
                "p50": round(_percentile(stage_values, 50.0), 6),
                "p95": round(_percentile(stage_values, 95.0), 6),
                "p99": round(_percentile(stage_values, 99.0), 6),
                "max": round(float(stage_values[-1]), 6),
                "mean": round(float(np.mean(stage_values)), 6),
            }
        summary["stages"] = stage_summary
    return summary
