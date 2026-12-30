# Performance

## Objective

The requested target is p95 latency at or below 200 ms for a specified single-frame neural inference path on a named device and fixed resolution. It is not a universal guarantee. As of 0.2.25 the target is **unverified**.

## Benchmark classes

| Class | Status in 0.2.25 |
|---|---|
| Model only | Not available; no neural weights |
| Inference path | Not available; no neural weights |
| Full inspection path | Measured for the deterministic reference baseline |
| High resolution tiled path | Measured on synthetic 2000x1500 to 8000x6000 full-color JPEGs, and on five 4000x3000 internet photos |
| Fast scan preset | Measured on synthetic and internet images; preview cap is recorded in evidence |

## Measured result: reference baseline on container CPU

Environment: gVisor container, Linux 4.19.0, x86_64, 2 logical CPUs, CPU model not exposed, no accelerator, Python 3.12.3, NumPy 2.6.0, Pillow 13.0.0, Pydantic 2.14.4, Rust 1.101.0 with `skerry6native` active, g++ 13.3.0 for the C++ box-index engine.

Workload: one 640x480 RGB PNG with a synthetic dark vertical line, `surface_segmentation` task, `reference` backend, single tile, batch size 1, 3 warm-up iterations, 30 timed iterations. Boundary: decode, validation, quality, preprocessing, baseline inference, postprocessing, geospatial decision, bundle validation, hash computation. Evidence file writing is excluded.

| Metric | 0.2.24 | 0.2.25 |
|---|---:|---:|
| p50 | 97.98 ms | 33.83 ms |
| p90 | 131.65 ms | 38.78 ms |
| p95 | 141.00 ms | 41.51 ms |
| p99 | 147.42 ms | 41.69 ms |
| min | 87.49 ms | 30.35 ms |
| max | 147.42 ms | 41.69 ms |
| mean | 106.77 ms | 34.69 ms |
| throughput | 9.37 images/s | 28.83 images/s |

0.2.25 stage means: decode and validate 15.21 ms, quality 9.83 ms, preprocessing 6.22 ms, inference 0.18 ms, postprocessing 2.55 ms, geospatial 0.02 ms. Connected components, RLE encoding, quality metrics, and the surface baseline probability map now run in the C++ engine with Python fallback. This single-image measurement does not include the tracker, which is used by the video pipeline.

Raw report: `benchmarks/results/cpureferencebenchmark_latest.json` after running the script. The results directory is ignored by Git, so the report is generated locally.

Reproduce:

```bash
python scripts/runbenchmarks.py . 30 3
```

## Measured result: tracker index backends on synthetic frames

Environment: same gVisor container, Linux 4.19.0-gvisor, x86_64, 2 logical CPUs, CPU model not exposed, no accelerator, Python 3.12.3, NumPy 2.6.0, Pillow 13.0.0, Pydantic 2.14.4, C++ engine `0.2.25` built as C++23 with g++ 13.3.0. The Rust extension was not installed in this fresh virtual environment, so this run does not report a Rust backend. Python 3.15 is configured as the package target, but the local interpreter is 3.12.3.

Workload: 60 synthetic frames of 1280x720 coordinates with 100 moving detections and 12 random distractor detections per frame (112 detections per frame), 3 classes, 100 ms frame interval, seed `20261230`. Tracker config: `iou_threshold` 0.3, `min_hits` 2, `max_misses` 2, class-aware matching, `cell_size` 64.0, `max_index_cells` 100000. Each timed iteration runs a full tracker sequence update in one Python process. Boundary: tracker update only over precomputed detections; image decode, frame quality, inference, evidence writing, and video decoding are excluded. Ctypes call overhead is included in the C++ path. Warm-up per run: 3 iterations. Timed iterations per run: 20. Independent runs: 5 (100 timed sequences per backend).

| Backend | Active implementation | p50 (ms) | p90 (ms) | p95 (ms) | p99 (ms) | min (ms) | max (ms) | mean (ms) | ms/frame | max ms/frame | frames/s |
|---|---|---|---|---|---|---|---|---|---|---|---|
| `native` | C++ (`cpp`) | 43.3568 | 50.9250 | 55.1619 | 58.3289 | 35.0243 | 59.9167 | 44.0028 | 0.7334 | 0.9986 | 1363.55 |
| `grid` | Python (`python`) | 112.1357 | 126.3272 | 133.1789 | 148.9846 | 94.5238 | 150.2806 | 113.7422 | 1.8957 | 2.5047 | 527.51 |
| `brute` | Python (`python`) | 163.8960 | 188.6203 | 196.8154 | 224.9285 | 135.3522 | 226.7844 | 166.7069 | 2.7784 | 3.7797 | 359.91 |

Variance across the 5 independent runs (mean per 60-frame sequence, ms):

| Backend | Run means (ms) | Std (ms) | Min run mean (ms) | Max run mean (ms) | CV (%) |
|---|---|---|---|---|---|
| `native` | 43.16, 46.22, 39.88, 44.85, 45.90 | 2.3233 | 39.8773 | 46.2245 | 5.2798 |
| `grid` | 109.55, 117.59, 117.31, 116.40, 111.04 | 4.1679 | 109.5484 | 117.5898 | 3.6644 |
| `brute` | 160.07, 184.45, 175.08, 158.51, 155.43 | 11.1664 | 155.4311 | 184.4535 | 6.6982 |

Derived ratios from the combined 100 sequences: `native` mean was 2.5849x faster than `grid` and 3.7886x faster than `brute`; `grid` mean was 1.4657x faster than `brute`. Final track snapshots were identical across all three backends (`snapshots_identical_across_backends: true`). No single timed native frame was measured above 10 ms in this workload. The 5-run CV is about 4-7% depending on backend, so small differences below that are not meaningful. The 0.2.25 matcher code is unchanged from 0.2.24; the run-to-run difference (0.2.24 native mean 40.06 ms) is container variance.

Interpretation and limits:

- This measures the tracker update loop on synthetic boxes, not image or video processing and not a neural model. The full single-image pipeline remains well above 10 ms as shown above.
- Ratios and variance come from one container and this workload; treat them as indicative, not as a universal speedup. The 0.2.25 C++ matcher uses flat cell buckets, reserved maps, seen stamps, and flat match flags instead of per-query vectors and hash sets.
- The C++ path processes the full assignment in one ctypes call per frame, while the Python grid path performs a Python query per detection; the gap reflects both the index and the call boundary.
- The improvement from the 0.2.21 run (59.41 ms native mean) to 0.2.24 (40.06 ms) was about 1.48x in this environment; the 0.2.25 rerun measured 44.00 ms with the same matcher code. None of these is a claim of thousands, millions, or billions of times faster.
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

## v0.2.25 synthetic inspection stage latency

Measured on the container CPU with Python 3.12.3 and NumPy from the local environment using `scripts/benchmarkinspection.py . 15 3`: 640x480 synthetic RGB crack fixture, seed 20261230, 3 warm-up and 15 measured iterations per stage. The report is stored in `benchmarks/results/inspectionbenchmark_latest.json` (ignored by Git). Hard metadata is recorded in the JSON report; the container CPU is unnamed.

| Stage | p50 ms | p95 ms | p99 ms | max ms | Samples |
|---|---:|---:|---:|---:|---:|
| Image quality gate | 8.90 | 10.00 | 10.19 | 10.24 | 15 |
| Photometric normalization and prediction diff | 82.25 | 101.66 | 102.48 | 102.68 | 15 |
| Repeat-survey registration | 73.10 | 78.67 | 78.69 | 78.70 | 15 |
| Tiling reconstruction | 49.71 | 54.13 | 54.71 | 54.85 | 15 |
| Defect metrics | 5.87 | 8.76 | 8.79 | 8.80 | 15 |
| Condition trend | 0.09 | 0.10 | 0.11 | 0.11 | 15 |

These numbers are single-run synthetic stage measurements on one unnamed CPU. They are not a claim of real-world inspection accuracy, neural inference speed, or GPU performance. No trained model weights, CUDA, TensorRT, Triton, or Mojo backend was available or verified.

## v0.2.25 fast preset and large images

`scripts/benchmarklargeimages.py . 3 1` generates temporary synthetic full-color RGB JPEG quality 90 images with a dark vertical line, runs 1 warm-up and 3 timed iterations per size and preset, and writes `benchmarks/results/largeimagebenchmark_latest.json`. `fast` applies a 1600 px long-edge preview cap and records `preview_applied`, `preview_max_edge`, and `working_scale`; `balanced` keeps full resolution.

| Source size | Preset | Working size | Preview | p50 ms | p95 ms |
|---|---|---|---:|---:|---:|
| 640x480 | fast | 640x480 | no | 23.16 | 24.46 |
| 640x480 | balanced | 640x480 | no | 21.25 | 25.28 |
| 2000x1500 | fast | 1600x1200 | yes | 244.97 | 253.91 |
| 2000x1500 | balanced | 2000x1500 | no | 318.29 | 320.58 |
| 4000x3000 | fast | 1600x1200 | yes | 266.16 | 267.26 |
| 4000x3000 | balanced | 4000x3000 | no | 1460.68 | 1463.10 |
| 8000x6000 | fast | 1600x1200 | yes | 358.43 | 371.25 |
| 8000x6000 | balanced | 8000x6000 | no | 6490.97 | 6503.42 |

Measured internet image runs (`scripts/testinternetimages.py`, reports ignored by Git):

| Run | Images | Processed / failed | Per-image p50 | Per-image p95 | Total wall |
|---|---:|---:|---:|---:|---:|
| Picsum 320x240, fast, 10 workers | 1000 | 1000 / 0 | 15.01 ms | 27.79 ms | 39.01 s (download-bound) |
| Picsum 4000x3000, fast, 2 workers | 5 | 5 / 0 | 448.95 ms | 652.69 ms | 3.67 s |
| Picsum 4000x3000, balanced, 2 workers | 5 | 5 / 0 | 2608.99 ms | 3227.73 ms | 8.55 s |
| Wikimedia 1920 px thumbnail, fast, 1 worker | 30 | 30 / 0 | 332.17 ms | 594.94 ms | 39.43 s |

The 0.2.24 1000-image Picsum run measured 78.87 s total, p50 72.95 ms, p95 128.03 ms, mean 78.10 ms. The 0.2.25 run measures 15.01 ms p50 and 27.79 ms p95 per image; the remaining 39 s wall time is dominated by downloading 1000 images. Wikimedia images used standard 1920 px thumbnails because original-file URLs and 2000 px requests were rate-limited with HTTP 429. These runs measure ingestion robustness, licensing checks, and latency only, not defect accuracy. See `docs/decisions/025versionaudit.md` for full counts, licenses, and limits.

Reproduce:

```bash
python scripts/benchmarklargeimages.py . 3 1
python scripts/testinternetimages.py . --source picsum --count 1000 --workers 10 --preset fast
python scripts/testinternetimages.py . --source wikimedia --count 30 --thumb-width 1920 --workers 1 --preset fast
python scripts/benchmark48mp.py .
python scripts/testinternetimages.py . --source wikimedia --count 1000 --workers 4 --preset fast
```

Additional measured runs:

| Run | Images | Processed / failed | Per-image p50 | Per-image p95 | Total wall |
|---|---:|---:|---:|---:|---:|
| Synthetic 48 MP JPEG, fast | 1 | 1 / 0 | 203 ms total | 223 ms total | 0.22 s |
| Synthetic 48 MP JPEG, balanced | 1 | 1 / 0 | 3.30 s total | 3.97 s total | 3.97 s |
| Wikimedia 320 px thumbnail, fast, 4 workers | 1000 | 995 / 5 | 11.46 ms | 27.42 ms | 820.97 s |

The 48 MP fast path downscales to 1600 px and records `preview_applied`, `preview_max_edge`, and `working_scale`. The balanced path keeps full resolution and is the accuracy path; it measured 3.30-3.97 s on the 2 vCPU sandbox. Live camera mode defaults to `fast` and writes annotated frames with track speeds and 1-5 frame predictions.
