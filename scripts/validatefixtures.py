from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image

from skerry6.evaluation.segmentationmetrics import evaluate_segmentation
from skerry6.processing.tiling import Tile, map_box_to_source, plan_tiles


def build_synthetic_crack(size: int = 640) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(20261229)
    image = np.clip(190 + rng.normal(0, 3, (size, size, 3)), 0, 255).astype(np.uint8)
    image[40 : size - 40, size // 2 - 1 : size // 2 + 2] = 20
    truth = np.zeros((size, size), dtype=bool)
    truth[40 : size - 40, size // 2 - 1 : size // 2 + 2] = True
    return image, truth


def main() -> int:
    root = Path(sys.argv[1]) if len(sys.argv) > 1 else Path.cwd()
    fixture_dir = root / "tests" / "fixtures"
    fixture_dir.mkdir(parents=True, exist_ok=True)
    image, truth = build_synthetic_crack()
    image_path = fixture_dir / "synthetic_crack.png"
    Image.fromarray(image, mode="RGB").save(image_path)
    mask_path = fixture_dir / "synthetic_crack_mask.png"
    Image.fromarray((truth.astype(np.uint8) * 255), mode="L").save(mask_path)
    from skerry6.models.unetbaseline import ClassicalSurfaceBaseline

    mask = ClassicalSurfaceBaseline().predict(image)
    metrics = evaluate_segmentation(mask.binary(), truth)
    tiles = plan_tiles(image.shape[1], image.shape[0], 256, 64, 32)
    mapped = map_box_to_source((0.0, 0.0, 10.0, 10.0), Tile(0, 10, 20, 256, 256), image.shape[1], image.shape[0])
    summary = {
        "image": str(image_path.relative_to(root)),
        "image_sha256": __import__("skerry6.evidence.hashing", fromlist=["sha256_file"]).sha256_file(image_path),
        "tile_count": len(tiles),
        "mapped_box": list(mapped),
        "baseline_metrics": metrics,
        "note": "synthetic fixture validates geometry and pipeline behavior only; it does not measure real-world accuracy",
    }
    output = fixture_dir / "fixture_report.json"
    output.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"fixture_report": str(output), "dice": metrics["dice"], "iou": metrics["iou"]}, indent=2))
    return 0


if __name__ == "__main__":
    with tempfile.TemporaryDirectory():
        sys.exit(main())
