from __future__ import annotations

import json
import platform
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image

from skerry6.config.settings import InspectionConfig
from skerry6.evidence.hashing import sha256_file
from skerry6.pipeline.runner import inspect_image
from skerry6.runtime.backends import probe_backends
from skerry6.utils.versions import runtime_versions


def cpu_model() -> str:
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.exists():
        for line in cpuinfo.read_text(encoding="utf-8", errors="ignore").splitlines():
            if line.lower().startswith("model name"):
                return line.split(":", 1)[1].strip()
    return platform.processor() or "unknown"


def rust_version() -> str | None:
    try:
        completed = subprocess.run(["rustc", "--version"], capture_output=True, text=True, check=True)
    except Exception:
        return None
    return completed.stdout.strip()


def percentile(ordered: list[float], p: float) -> float:
    index = min(len(ordered) - 1, max(0, int(round((p / 100.0) * (len(ordered) - 1)))))
    return round(ordered[index], 4)


def make_fixture(path: Path, width: int, height: int) -> None:
    rng = np.random.default_rng(42)
    image = np.clip(190 + rng.normal(0, 3, (height, width, 3)), 0, 255).astype(np.uint8)
    image[height // 10 : height - height // 10, width // 2 - 1 : width // 2 + 2] = 22
    Image.fromarray(image, mode="RGB").save(path)


def main() -> int:
    root = Path(sys.argv[1]) if len(sys.argv) > 1 else Path.cwd()
    iterations = int(sys.argv[2]) if len(sys.argv) > 2 else 30
    warmup = int(sys.argv[3]) if len(sys.argv) > 3 else 3
    work_dir = root / "benchmarks" / "results"
    work_dir.mkdir(parents=True, exist_ok=True)
    fixture_path = work_dir / "benchmark_frame_640x480.png"
    make_fixture(fixture_path, 640, 480)
    config = InspectionConfig()
    for _ in range(warmup):
        inspect_image(fixture_path, config)
    timings: list[float] = []
    stage_totals: dict[str, list[float]] = {}
    for _ in range(iterations):
        started = time.perf_counter()
        result = inspect_image(fixture_path, config)
        timings.append((time.perf_counter() - started) * 1000.0)
        for key, value in result.bundle["processing_timestamps"]["stage_timings_ms"].items():
            if isinstance(value, (int, float)):
                stage_totals.setdefault(key, []).append(float(value))
    ordered = sorted(timings)
    report = {
        "software_version": runtime_versions()["skerry6"],
        "benchmark": "full_inspection_path_cpu_single_image",
        "benchmark_description": "Reference baseline CPU latency for one 640x480 inspection frame; not a neural model benchmark",
        "benchmark_class": "full_inspection_benchmark",
        "boundary": "decode, validation, quality, tiled preprocessing, reference baseline inference, postprocessing, geospatial decision, bundle validation, evidence persistence skipped",
        "image": fixture_path.name,
        "image_width": 640,
        "image_height": 480,
        "image_sha256": sha256_file(fixture_path),
        "task": config.task,
        "backend": config.backend,
        "model_identifier": "reference_surface_baseline@1",
        "model_is_trained_neural_network": False,
        "batch_size": 1,
        "warmup_iterations": warmup,
        "timed_iterations": iterations,
        "timings_ms": [round(t, 4) for t in timings],
        "p50_ms": percentile(ordered, 50),
        "p90_ms": percentile(ordered, 90),
        "p95_ms": percentile(ordered, 95),
        "p99_ms": percentile(ordered, 99),
        "min_ms": round(ordered[0], 4),
        "max_ms": round(ordered[-1], 4),
        "mean_ms": round(sum(ordered) / len(ordered), 4),
        "throughput_fps": round(1000.0 / (sum(ordered) / len(ordered)), 4),
        "stage_mean_ms": {key: round(sum(values) / len(values), 4) for key, values in sorted(stage_totals.items())},
        "hardware": {
            "cpu_model": cpu_model(),
            "logical_cpus": __import__("os").cpu_count(),
            "accelerator": "none",
            "memory": "container limited, see /proc/meminfo",
            "operating_system": platform.platform(),
            "kernel": platform.release(),
            "virtualized": "gvisor container sandbox",
        },
        "runtime": runtime_versions(),
        "rust_version": rust_version(),
        "backends": probe_backends(),
        "target_200ms_claim": "not_applicable_reference_backend_not_a_neural_model",
        "neural_model_latency_verified": False,
        "reproduce": "python scripts/runbenchmarks.py . 30 3",
        "note": "This measures the deterministic reference surface baseline, not RF-DETR or any trained neural model. The 200 ms p95 neural inference objective remains unverified.",
    }
    timestamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    output = work_dir / f"cpureferencebenchmark_{timestamp}.json"
    output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    latest = work_dir / "cpureferencebenchmark_latest.json"
    latest.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"report": str(output), "p50_ms": report["p50_ms"], "p95_ms": report["p95_ms"], "mean_ms": report["mean_ms"]}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
