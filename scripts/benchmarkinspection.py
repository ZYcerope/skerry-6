from __future__ import annotations

import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

from skerry6.evaluation.defectmetrics import evaluate_defect_segmentation
from skerry6.evaluation.latencymetrics import summarize_latency
from skerry6.geospatial.trend import estimate_condition_trend
from skerry6.models.unetbaseline import ClassicalSurfaceBaseline
from skerry6.processing.photometric import compare_predictions, normalize_illumination
from skerry6.processing.quality import assess_image_quality
from skerry6.processing.registration import register_repeat_survey
from skerry6.processing.tiling import Tile, plan_tiles, reconstruct_tile_masks, tile_mask_to_source
from skerry6.version import __version__


def _commit(root: Path) -> str | None:
    try:
        completed = subprocess.run(["git", "rev-parse", "HEAD"], cwd=root, capture_output=True, text=True, check=False)
    except OSError:
        return None
    if completed.returncode != 0:
        return None
    return completed.stdout.strip()


def _synthetic_surface(width: int, height: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    image = np.clip(190 + rng.normal(0, 3, (height, width, 3)), 0, 255).astype(np.uint8)
    image[height // 8 : height - height // 8, width // 2 - 1 : width // 2 + 2] = 25
    return image


def _measure(callable_fn: Any, iterations: int, warmup: int) -> list[float]:
    for _ in range(warmup):
        callable_fn()
    samples: list[float] = []
    for _ in range(iterations):
        started = time.perf_counter()
        callable_fn()
        samples.append((time.perf_counter() - started) * 1000.0)
    return samples


def main() -> int:
    root = Path(sys.argv[1]) if len(sys.argv) > 1 else Path.cwd()
    iterations = int(sys.argv[2]) if len(sys.argv) > 2 else 15
    warmup = int(sys.argv[3]) if len(sys.argv) > 3 else 3
    image = _synthetic_surface(640, 480, 20261230)
    later = np.roll(image, shift=(4, -6), axis=(0, 1))
    tiles = plan_tiles(1280, 960, 640, 96, 64)
    baseline = ClassicalSurfaceBaseline()
    mask = baseline.predict(image).binary()
    truth = np.zeros_like(mask)
    truth[60:420, 318:321] = True
    tiled_masks = [(tile, np.ones((tile.height, tile.width), dtype=np.float32)) for tile in tiles[:4]]
    observations = [{"day": day, "value": 1.0 + day / 30.0, "unit": "area_percent"} for day in (0, 30, 60, 90, 120)]

    def quality_step() -> dict[str, Any]:
        return assess_image_quality(image, task="surface_segmentation")

    def photometric_step() -> dict[str, Any]:
        normalized, _ = normalize_illumination(image, block_size=64, strength=0.5)
        return compare_predictions(mask, baseline.predict(normalized).binary())

    def registration_step() -> dict[str, Any]:
        return register_repeat_survey(image, later)

    def tiling_step() -> np.ndarray:
        reconstructed = reconstruct_tile_masks(tiled_masks, (960, 1280), mode="max")
        first: Tile = tiles[0]
        single = tile_mask_to_source(np.ones((first.height, first.width), dtype=np.float32), first, (960, 1280))
        return reconstructed + single

    def segmentation_metrics_step() -> dict[str, Any]:
        return evaluate_defect_segmentation(mask, truth, background=~truth, ground_sampling_distance_m=0.001)

    def trend_step() -> dict[str, Any]:
        return estimate_condition_trend(observations)

    stages: dict[str, Any] = {}
    stage_timings: dict[str, list[dict[str, float]]] = {}
    for name, function in [
        ("image_quality_gate", quality_step),
        ("photometric_normalization_and_prediction_diff", photometric_step),
        ("repeat_survey_registration", registration_step),
        ("tiling_reconstruction", tiling_step),
        ("defect_metrics", segmentation_metrics_step),
        ("condition_trend", trend_step),
    ]:
        stage_started = time.perf_counter()
        samples = _measure(function, iterations, warmup)
        summary = summarize_latency(samples, warmup=warmup)
        summary["wall_time_ms"] = round((time.perf_counter() - stage_started) * 1000.0, 4)
        stages[name] = summary
        stage_timings[name] = [{"stage": value} for value in samples]

    report: dict[str, Any] = {
        "software_version": __version__,
        "benchmark": "inspection_stages_synthetic",
        "benchmark_class": "cpu_synthetic_stage_latency",
        "source_commit": _commit(root),
        "os": platform.platform(),
        "cpu": platform.processor() or platform.machine(),
        "logical_cpu_count": os.cpu_count(),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "iterations": iterations,
        "warmup": warmup,
        "input": {"width": 640, "height": 480, "format": "synthetic_rgb_uint8", "seed": 20261230},
        "fixture_note": "synthetic image validates pipeline behavior only; it does not measure real-world inspection accuracy or GPU inference latency",
        "hardware_note": "unnamed container CPU; accelerator unavailable; report valid only for this machine and workload",
        "stages": stages,
    }
    output = root / "benchmarks" / "results" / "inspectionbenchmark_latest.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    headline = {
        "output": str(output.relative_to(root)),
        "stages": {name: {"p50_ms": value["p50"], "p95_ms": value["p95"], "p99_ms": value["p99"], "max_ms": value["max"], "samples": value["sample_count"]} for name, value in stages.items()},
    }
    print(json.dumps(headline, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
