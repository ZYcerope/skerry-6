from __future__ import annotations

import json
import math
import os
import platform
import random
import sys
import time
from pathlib import Path

from skerry6.runtime import cppbridge
from skerry6.runtime.backends import probe_backends
from skerry6.tracking.tracker import MultiObjectTracker, TrackerConfig
from skerry6.utils.versions import runtime_versions
from skerry6.vision.detection import Detection


def cpu_model() -> str:
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.exists():
        for line in cpuinfo.read_text(encoding="utf-8", errors="ignore").splitlines():
            if line.lower().startswith("model name"):
                return line.split(":", 1)[1].strip()
    return platform.processor() or "unknown"


def percentile(ordered: list[float], p: float) -> float:
    index = min(len(ordered) - 1, max(0, int(round((p / 100.0) * (len(ordered) - 1)))))
    return round(ordered[index], 4)


def make_sequence(frames: int, objects: int, distractors: int, seed: int) -> list[list[Detection]]:
    rng = random.Random(seed)
    width = 1280.0
    height = 720.0
    movers = []
    for index in range(objects):
        box_w = rng.uniform(28.0, 64.0)
        box_h = rng.uniform(28.0, 64.0)
        x = rng.uniform(0.0, width - box_w)
        y = rng.uniform(0.0, height - box_h)
        vx = rng.uniform(-6.0, 6.0)
        vy = rng.uniform(-4.0, 4.0)
        class_id = index % 3
        movers.append((x, y, vx, vy, box_w, box_h, class_id))
    sequence: list[list[Detection]] = []
    for frame in range(frames):
        detections: list[Detection] = []
        for x, y, vx, vy, box_w, box_h, class_id in movers:
            left = min(max(x + vx * frame, 0.0), width - box_w)
            top = min(max(y + vy * frame, 0.0), height - box_h)
            detections.append(
                Detection(
                    class_id=class_id,
                    label=f"class_{class_id}",
                    confidence=0.9,
                    box=(left, top, left + box_w, top + box_h),
                )
            )
        for _ in range(distractors):
            box_w = rng.uniform(18.0, 44.0)
            box_h = rng.uniform(18.0, 44.0)
            left = rng.uniform(0.0, width - box_w)
            top = rng.uniform(0.0, height - box_h)
            class_id = rng.randrange(0, 3)
            detections.append(
                Detection(
                    class_id=class_id,
                    label=f"class_{class_id}",
                    confidence=rng.uniform(0.3, 0.7),
                    box=(left, top, left + box_w, top + box_h),
                )
            )
        sequence.append(detections)
    return sequence


def run_sequence(sequence: list[list[Detection]], backend: str, config: TrackerConfig) -> tuple[list[dict[str, object]], str]:
    tracker = MultiObjectTracker(
        TrackerConfig(
            iou_threshold=config.iou_threshold,
            min_hits=config.min_hits,
            max_misses=config.max_misses,
            class_aware=config.class_aware,
            max_extrapolation_s=config.max_extrapolation_s,
            index_backend=backend,
            cell_size=config.cell_size,
            max_index_cells=config.max_index_cells,
        )
    )
    for frame_index, detections in enumerate(sequence):
        tracker.update(detections, frame_index * 100_000_000)
    return tracker.snapshot(), tracker.active_backend


def timed_sequence(sequence: list[list[Detection]], backend: str, config: TrackerConfig, warmup: int, iterations: int) -> list[float]:
    timings: list[float] = []
    for _ in range(warmup):
        run_sequence(sequence, backend, config)
    for _ in range(iterations):
        started = time.perf_counter()
        run_sequence(sequence, backend, config)
        timings.append((time.perf_counter() - started) * 1000.0)
    return timings


def summarize(timings: list[float], frames: int) -> dict[str, object]:
    ordered = sorted(timings)
    mean_ms = sum(ordered) / len(ordered)
    return {
        "timings_ms": [round(t, 4) for t in timings],
        "p50_ms": percentile(ordered, 50),
        "p90_ms": percentile(ordered, 90),
        "p95_ms": percentile(ordered, 95),
        "p99_ms": percentile(ordered, 99),
        "min_ms": round(ordered[0], 4),
        "max_ms": round(ordered[-1], 4),
        "mean_ms": round(mean_ms, 4),
        "ms_per_frame": round(mean_ms / frames, 4),
        "max_ms_per_frame": round(ordered[-1] / frames, 4),
        "sequences_per_second": round(1000.0 / mean_ms, 4),
        "frames_per_second": round(1000.0 * frames / mean_ms, 4),
    }


def variance_summary(run_means: list[float]) -> dict[str, object]:
    mean = sum(run_means) / len(run_means)
    variance = sum((value - mean) ** 2 for value in run_means) / len(run_means)
    std = math.sqrt(variance)
    return {
        "runs": len(run_means),
        "run_mean_ms": [round(value, 4) for value in run_means],
        "mean_of_run_means_ms": round(mean, 4),
        "run_mean_std_ms": round(std, 4),
        "run_mean_min_ms": round(min(run_means), 4),
        "run_mean_max_ms": round(max(run_means), 4),
        "coefficient_of_variation_percent": round(std / mean * 100.0, 4) if mean > 0.0 else 0.0,
    }


def main() -> int:
    root = Path(sys.argv[1]) if len(sys.argv) > 1 else Path.cwd()
    iterations = int(sys.argv[2]) if len(sys.argv) > 2 else 20
    frames = int(sys.argv[3]) if len(sys.argv) > 3 else 60
    objects = int(sys.argv[4]) if len(sys.argv) > 4 else 100
    distractors = int(sys.argv[5]) if len(sys.argv) > 5 else 12
    runs = int(sys.argv[6]) if len(sys.argv) > 6 else 1
    warmup = 3
    if iterations <= 0 or frames <= 0 or objects <= 0 or distractors < 0 or runs <= 0:
        sys.stderr.write("iterations, frames, objects, and runs must be positive; distractors must not be negative\n")
        return 2
    if not cppbridge.cpp_available():
        sys.stderr.write("C++ engine is not built; run scripts/buildcpp.py before the tracker index benchmark\n")
        return 2
    config = TrackerConfig(iou_threshold=0.3, min_hits=2, max_misses=2, class_aware=True, index_backend="native", cell_size=64.0, max_index_cells=100_000)
    sequence = make_sequence(frames, objects, distractors, seed=20261230)
    snapshots: dict[str, list[dict[str, object]]] = {}
    active_backends: dict[str, str] = {}
    results: dict[str, dict[str, object]] = {}
    for backend in ("native", "grid", "brute"):
        snapshot, active = run_sequence(sequence, backend, config)
        snapshots[backend] = snapshot
        active_backends[backend] = active
        timings: list[float] = []
        run_means: list[float] = []
        for _ in range(runs):
            run_timings = timed_sequence(sequence, backend, config, warmup=warmup, iterations=iterations)
            timings.extend(run_timings)
            run_means.append(sum(run_timings) / len(run_timings))
        results[backend] = summarize(timings, frames)
        results[backend]["variance"] = variance_summary(run_means)
    parity = snapshots["native"] == snapshots["grid"] == snapshots["brute"]
    native_mean = float(results["native"]["mean_ms"])
    grid_mean = float(results["grid"]["mean_ms"])
    brute_mean = float(results["brute"]["mean_ms"])
    report = {
        "software_version": runtime_versions()["skerry6"],
        "benchmark": "tracker_index_backends_synthetic_frames",
        "benchmark_description": "MultiObjectTracker update loop on deterministic synthetic detection frames, comparing the compiled C++ box index with the Python grid index and Python brute-force index",
        "benchmark_class": "tracker_index_only",
        "boundary": "tracker.update over precomputed detections; excludes image decode, frame quality, inference, evidence writing, and video decoding",
        "synthetic_workload": {
            "seed": 20261230,
            "frame_count": frames,
            "frame_width": 1280,
            "frame_height": 720,
            "moving_objects_per_frame": objects,
            "random_distractor_detections_per_frame": distractors,
            "detections_per_frame": objects + distractors,
            "class_count": 3,
            "frame_interval_ms": 100.0,
        },
        "tracker_config": {
            "iou_threshold": config.iou_threshold,
            "min_hits": config.min_hits,
            "max_misses": config.max_misses,
            "class_aware": config.class_aware,
            "max_extrapolation_s": config.max_extrapolation_s,
            "cell_size": config.cell_size,
            "max_index_cells": config.max_index_cells,
        },
        "warmup_iterations": warmup,
        "timed_iterations": iterations,
        "run_count": runs,
        "results": results,
        "active_backends": active_backends,
        "snapshots_identical_across_backends": parity,
        "final_track_count": len(snapshots["native"]),
        "speedup_native_vs_grid": round(grid_mean / native_mean, 4),
        "speedup_native_vs_brute": round(brute_mean / native_mean, 4),
        "speedup_grid_vs_brute": round(brute_mean / grid_mean, 4),
        "hardware": {
            "cpu_model": cpu_model(),
            "logical_cpus": os.cpu_count(),
            "accelerator": "none",
            "operating_system": platform.platform(),
            "kernel": platform.release(),
            "virtualized": "gvisor container sandbox",
        },
        "runtime": runtime_versions(),
        "cpp_version": cppbridge.cpp_version(),
        "backends": probe_backends(),
        "reproduce": f"python scripts/benchmarktracker.py . {iterations} {frames} {objects} {distractors} {runs}",
        "note": "Timings cover only the tracker update loop on synthetic detections in one Python process with ctypes overhead included. Results apply to this container CPU and workload only. They are not a neural model benchmark.",
    }
    work_dir = root / "benchmarks" / "results"
    work_dir.mkdir(parents=True, exist_ok=True)
    timestamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    output = work_dir / f"trackerindexbenchmark_{timestamp}.json"
    output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    latest = work_dir / "trackerindexbenchmark_latest.json"
    latest.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    summary = {
        "report": str(output),
        "snapshots_identical_across_backends": parity,
        "active_backends": active_backends,
        "mean_ms": {backend: results[backend]["mean_ms"] for backend in results},
        "p50_ms": {backend: results[backend]["p50_ms"] for backend in results},
        "p95_ms": {backend: results[backend]["p95_ms"] for backend in results},
        "max_ms_per_frame": {backend: results[backend]["max_ms_per_frame"] for backend in results},
        "frames_per_second": {backend: results[backend]["frames_per_second"] for backend in results},
        "variance": {backend: results[backend]["variance"] for backend in results},
        "speedup_native_vs_grid": report["speedup_native_vs_grid"],
        "speedup_native_vs_brute": report["speedup_native_vs_brute"],
    }
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
