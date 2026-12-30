from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
from PIL import Image

from skerry6.config.settings import InspectionConfig
from skerry6.evidence.export import atomic_write_json
from skerry6.pipeline.runner import inspect_image


def _make_image(path: Path, width: int, height: int) -> None:
    xs = np.linspace(0.0, 1.0, width, dtype=np.float32)
    ys = np.linspace(0.0, 1.0, height, dtype=np.float32)
    grid_x, grid_y = np.meshgrid(xs, ys)
    red = (100.0 + 120.0 * grid_x).astype(np.uint8)
    green = (80.0 + 100.0 * grid_y).astype(np.uint8)
    blue = (90.0 + 80.0 * (1.0 - grid_x)).astype(np.uint8)
    image = np.stack((red, green, blue), axis=2)
    Image.fromarray(image, mode="RGB").save(path, format="JPEG", quality=90, optimize=True)


def _run(path: Path, config: InspectionConfig) -> dict[str, object]:
    started = time.perf_counter()
    result = inspect_image(path, config)
    elapsed_ms = (time.perf_counter() - started) * 1000.0
    bundle = result.bundle
    return {
        "preset": config.preset,
        "elapsed_ms": round(elapsed_ms, 3),
        "under_2000_ms": bool(elapsed_ms < 2000.0),
        "total_ms": bundle["processing_timestamps"]["total_ms"],
        "stage_timings_ms": bundle["processing_timestamps"]["stage_timings_ms"],
        "working_width": bundle["asset"]["working_width"],
        "working_height": bundle["asset"]["working_height"],
        "preview_applied": bundle["asset"].get("preview_applied"),
        "scan_preset": bundle["preprocessing"].get("preset"),
    }


def main() -> None:
    output_dir = Path("benchmarks/results")
    output_dir.mkdir(parents=True, exist_ok=True)
    image_path = output_dir / "synthetic_48mp.jpg"
    if not image_path.exists():
        _make_image(image_path, 8192, 5824)
    from skerry6.io.imageinput import load_image

    _, asset = load_image(image_path)
    results = []
    for preset in ("fast", "balanced"):
        config = InspectionConfig(task="object_detection", backend="reference", preset=preset, scan_max_edge=1600)
        results.append(_run(image_path, config))
    report = {
        "benchmark": "synthetic_48_megapixel_image",
        "image": str(image_path),
        "source_width": asset["source_width"],
        "source_height": asset["source_height"],
        "megapixels": round(asset["source_width"] * asset["source_height"] / 1_000_000.0, 3),
        "results": results,
    }
    atomic_write_json(output_dir / "48mpbenchmark_latest.json", report)
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
