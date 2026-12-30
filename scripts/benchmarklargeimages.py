from __future__ import annotations

import json
import os
import platform
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from skerry6.config.settings import InspectionConfig
from skerry6.evaluation.latencymetrics import summarize_latency
from skerry6.pipeline.runner import inspect_image
from skerry6.version import __version__


def _commit(root: Path) -> str | None:
    try:
        completed = subprocess.run(["git", "rev-parse", "HEAD"], cwd=root, capture_output=True, text=True, check=False)
    except OSError:
        return None
    if completed.returncode != 0:
        return None
    return completed.stdout.strip()


def _synthetic(width: int, height: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    image = np.clip(186 + rng.normal(0, 3, (height, width, 3)), 0, 255).astype(np.uint8)
    image[height // 8 : height - height // 8, width // 2 - 2 : width // 2 + 2] = 18
    return image


def _parse_sizes(value: str) -> list[tuple[int, int]]:
    sizes: list[tuple[int, int]] = []
    for token in value.split(","):
        token = token.strip().lower()
        if not token:
            continue
        width_text, height_text = token.split("x")
        sizes.append((int(width_text), int(height_text)))
    return sizes


def main() -> int:
    root = Path(sys.argv[1]) if len(sys.argv) > 1 else Path.cwd()
    iterations = int(sys.argv[2]) if len(sys.argv) > 2 else 3
    warmup = int(sys.argv[3]) if len(sys.argv) > 3 else 1
    sizes = _parse_sizes(sys.argv[4]) if len(sys.argv) > 4 else [(640, 480), (2000, 1500), (4000, 3000), (8000, 6000)]
    presets = ("fast", "balanced")
    results: dict[str, Any] = {}
    with tempfile.TemporaryDirectory(prefix="skerry6_large_") as temp_name:
        temp_dir = Path(temp_name)
        for size_index, (width, height) in enumerate(sizes):
            path = temp_dir / f"synthetic_{width}x{height}.jpg"
            Image.fromarray(_synthetic(width, height, 20261230 + size_index), mode="RGB").save(path, quality=90)
            for preset in presets:
                config = InspectionConfig(preset=preset, scan_max_edge=1600)
                for _ in range(warmup):
                    inspect_image(path, config)
                timings: list[float] = []
                stage_totals: dict[str, list[float]] = {}
                last_bundle: dict[str, Any] = {}
                for _ in range(iterations):
                    started = time.perf_counter()
                    result = inspect_image(path, config)
                    timings.append((time.perf_counter() - started) * 1000.0)
                    last_bundle = result.bundle
                    for key, value in result.bundle["processing_timestamps"]["stage_timings_ms"].items():
                        if isinstance(value, (int, float)):
                            stage_totals.setdefault(key, []).append(float(value))
                summary = summarize_latency(timings, warmup=warmup)
                summary.pop("all_samples", None)
                asset = last_bundle.get("asset", {})
                key = f"{width}x{height}_{preset}"
                results[key] = {
                    "source_width": width,
                    "source_height": height,
                    "preset": preset,
                    "working_width": asset.get("working_width"),
                    "working_height": asset.get("working_height"),
                    "preview_applied": bool(asset.get("preview_applied", False)),
                    "working_scale": asset.get("working_scale", 1.0),
                    "latency_ms": summary,
                    "stage_mean_ms": {name: round(sum(values) / len(values), 4) for name, values in sorted(stage_totals.items())},
                    "timings_ms": [round(value, 4) for value in timings],
                }
                print(
                    f"{width}x{height} {preset}: p50={summary['p50']:.2f}ms p95={summary['p95']:.2f}ms "
                    f"work={asset.get('working_width')}x{asset.get('working_height')} preview={asset.get('preview_applied')}",
                    flush=True,
                )
    report = {
        "software_version": __version__,
        "benchmark": "large_image_scan_synthetic",
        "benchmark_class": "cpu_synthetic_large_image_latency",
        "source_commit": _commit(root),
        "os": platform.platform(),
        "cpu": platform.processor() or platform.machine(),
        "logical_cpu_count": os.cpu_count(),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "iterations": iterations,
        "warmup": warmup,
        "input": "synthetic full-color RGB JPEG quality 90 with a dark vertical line; generated at runtime under a temporary directory and deleted",
        "fixture_note": "synthetic full-color images validate pipeline behavior, throughput, and scaling only; they do not measure real-world defect accuracy or neural inference latency",
        "hardware_note": "unnamed container CPU; accelerator unavailable; report valid only for this machine and workload",
        "preset_note": "fast applies a preview cap of 1600 px on the long edge before analysis and records preview_applied and working_scale; balanced analyzes full resolution with tiled processing",
        "results": results,
    }
    output = root / "benchmarks" / "results" / "largeimagebenchmark_latest.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(output.relative_to(root))}, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
