# Performance

## Objective

The requested target is p95 latency at or below 200 ms for a specified single-frame neural inference path on a named device and fixed resolution. It is not a universal guarantee. As of 0.2.23 the target is **unverified**.

## Benchmark classes

| Class | Status in 0.2.23 |
|---|---|
| Model only | Not available; no neural weights |
| Inference path | Not available; no neural weights |
| Full inspection path | Measured for the deterministic reference baseline |
| High resolution tiled path | Supported by pipeline; not separately profiled |

## Measured result: reference baseline on container CPU

Environment: gVisor container, Linux 4.19.0, x86_64, 2 logical CPUs, CPU model not exposed, no accelerator, Python 3.12.3, NumPy 2.6.0, Pillow 13.0.0, Pydantic 2.14.4, Rust 1.101.0 with `skerry6native` active, g++ 13.3.0 for the C++ box-index engine.

Workload: one 640x480 RGB PNG with a synthetic dark vertical line, `surface_segmentation` task, `reference` backend, single tile, batch size 1, 3 warm-up iterations, 30 timed iterations. Boundary: decode, validation, quality, preprocessing, baseline inference, postprocessing, geospatial decision, bundle validation, hash computation. Evidence file writing is excluded.

| Metric | Value |
|---|---|
| p50 | 97.9828 ms |
| p90 | 131.6475 ms |
| p95 | 141.0001 ms |
| p99 | 147.4157 ms |
| min | 87.4863 ms |
| max | 147.4157 ms |
| mean | 106.7697 ms |
| throughput | 9.366 images/s |

Stage means: decode and validate 15.98 ms, quality 7.27 ms, preprocessing 31.23 ms, inference 0.17 ms, postprocessing 47.28 ms, geospatial 0.02 ms. Postprocessing includes connected-component analysis implemented in pure Python; it is the next candidate for native acceleration. This single-image measurement does not include the tracker, which is used by the video pipeline.

Raw report: `benchmarks/results/cpureferencebenchmark_latest.json` after running the script. The results directory is ignored by Git, so the report is generated locally.

Reproduce:

```bash
python scripts/runbenchmarks.py . 30 3
```

## Measured result: tracker index backends on synthetic frames

Environment: same gVisor container, Linux 4.19.0-gvisor, x86_64, 2 logical CPUs, CPU model not exposed, no accelerator, Python 3.12.3, NumPy 2.6.0, Pillow 13.0.0, Pydantic 2.14.4, C++ engine `0.2.23` built as C++23 with g++ 13.3.0. The Rust extension was not installed in this fresh virtual environment, so this run does not report a Rust backend. Python 3.15 is configured as the package target, but the local interpreter is 3.12.3.

Workload: 60 synthetic frames of 1280x720 coordinates with 100 moving detections and 12 random distractor detections per frame (112 detections per frame), 3 classes, 100 ms frame interval, seed `20261230`. Tracker config: `iou_threshold` 0.3, `min_hits` 2, `max_misses` 2, class-aware matching, `cell_size` 64.0, `max_index_cells` 100000. Each timed iteration runs a full tracker sequence update in one Python process. Boundary: tracker update only over precomputed detections; image decode, frame quality, inference, evidence writing, and video decoding are excluded. Ctypes call overhead is included in the C++ path. Warm-up per run: 3 iterations. Timed iterations per run: 20. Independent runs: 5 (100 timed sequences per backend).

| Backend | Active implementation | p50 (ms) | p90 (ms) | p95 (ms) | p99 (ms) | min (ms) | max (ms) | mean (ms) | ms/frame | max ms/frame | frames/s |
|---|---|---|---|---|---|---|---|---|---|---|---|
| `native` | C++ (`cpp`) | 40.5048 | 42.5136 | 44.4793 | 51.5944 | 33.0676 | 57.4330 | 40.0555 | 0.6676 | 0.9572 | 1497.92 |
| `grid` | Python (`python`) | 108.9873 | 120.5631 | 126.3019 | 146.4516 | 88.9802 | 169.5702 | 109.3571 | 1.8226 | 2.8262 | 548.66 |
| `brute` | Python (`python`) | 155.4388 | 170.9472 | 181.9451 | 196.0880 | 137.2116 | 199.8937 | 156.9977 | 2.6166 | 3.3316 | 382.17 |

Variance across the 5 independent runs (mean per 60-frame sequence, ms):

| Backend | Run means (ms) | Std (ms) | Min run mean (ms) | Max run mean (ms) | CV (%) |
|---|---|---|---|---|---|
| `native` | 40.83, 40.32, 41.34, 41.01, 36.77 | 1.6732 | 36.7749 | 41.3432 | 4.1771 |
| `grid` | 103.53, 109.79, 107.85, 118.02, 107.59 | 4.7863 | 103.5339 | 118.0200 | 4.3768 |
| `brute` | 158.48, 157.46, 151.58, 149.75, 167.72 | 6.3141 | 149.7491 | 167.7246 | 4.0218 |

Derived ratios from the combined 100 sequences: `native` mean was 2.7301x faster than `grid` and 3.9195x faster than `brute`; `grid` mean was 1.4356x faster than `brute`. Final track snapshots were identical across all three backends (`snapshots_identical_across_backends: true`, 136 tracks). The slowest observed `native` sequence was 57.4330 ms, or 0.9572 ms per frame on average across its 60 frames; no single timed native frame was measured above 10 ms in this workload. The rotationally symmetric 5-run CV is about 4%, so small differences below that are not meaningful.

Interpretation and limits:

- This measures the tracker update loop on synthetic boxes, not image or video processing and not a neural model. The full single-image pipeline remains well above 10 ms as shown above.
- Ratios and variance come from one container and this workload; treat them as indicative, not as a universal speedup. The 0.2.23 C++ matcher uses flat cell buckets, reserved maps, seen stamps, and flat match flags instead of per-query vectors and hash sets.
- The C++ path processes the full assignment in one ctypes call per frame, while the Python grid path performs a Python query per detection; the gap reflects both the index and the call boundary.
- The improvement from the 0.2.21 run (59.41 ms native mean) to 0.2.23 (40.06 ms) is about 1.48x in this environment, far below a claim of thousands, millions, or billions of times faster.
- Raw report: `benchmarks/results/trackerindexbenchmark_latest.json` after running the script. The results directory is ignored by Git.

Reproduce:

```bash
python scripts/buildcpp.py
python scripts/benchmarktracker.py . 20 60 100 12 5
```

## Why the 200 ms claim is not made

- The reference baseline is not a neural model.
- No RF-DETR weights, PyTorch runtime, GPU, or edge device were available.
- No accuracy regression suite exists for quantized or compiled variants.

## Rules for future claims

- Name device, resolution, model, precision, backend, batch size, warm-up, and sync policy.
- Report p50, p90, p95, p99, min, max, mean, throughput, and memory.
- Separate cold start from warm inference.
- Re-run accuracy checks after any optimization.

## v0.2.23 synthetic inspection stage latency

Measured on the container CPU with Python 3.12.3 and NumPy from the local environment using `scripts/benchmarkinspection.py . 15 3`: 640x480 synthetic RGB crack fixture, seed 20261230, 3 warm-up and 15 measured iterations per stage. The report is stored in `benchmarks/results/inspectionbenchmark_latest.json` (ignored by Git). Hard metadata is recorded in the JSON report; the container CPU is unnamed.

| Stage | p50 ms | p95 ms | p99 ms | max ms | Samples |
|---|---:|---:|---:|---:|---:|
| Image quality gate | 21.03 | 21.95 | 22.02 | 22.04 | 15 |
| Photometric normalization and prediction diff | 96.46 | 107.16 | 108.71 | 109.09 | 15 |
| Repeat-survey registration | 69.19 | 80.60 | 83.07 | 83.69 | 15 |
| Tiling reconstruction | 46.37 | 51.57 | 52.19 | 52.34 | 15 |
| Defect metrics | 5.77 | 6.60 | 6.70 | 6.73 | 15 |
| Condition trend | 0.09 | 0.11 | 0.12 | 0.12 | 15 |

These numbers are single-run synthetic stage measurements on one unnamed CPU. They are not a claim of real-world inspection accuracy, neural inference speed, or GPU performance. No trained model weights, CUDA, TensorRT, Triton, or Mojo backend was available or verified.
