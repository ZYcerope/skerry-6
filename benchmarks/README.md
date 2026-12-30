# Benchmarks

Definitions, hardware manifests, and raw result metadata live here. Raw result files under `benchmarks/results/` are local measurements and are ignored by Git; only committed definitions and summaries belong in the repository.

## Benchmark classes

| Class | Boundary | Command |
|---|---|---|
| Model only | Prepared tensor to raw output | Not available without a neural backend |
| Inference path | Preprocessing, model, decoding | Not available without a neural backend |
| Full inspection | Decode through evidence assembly | `python scripts/runbenchmarks.py . 30 3` |
| Elevated resolution | Tiled high-resolution path | `python scripts/runbenchmarks.py` with larger fixtures |
| Tracker index backends | Tracker update loop on synthetic detections | `python scripts/benchmarktracker.py . 20 60 100 12` |

## Honest status

The only measured result for 0.22.0 is the deterministic reference surface baseline on a container CPU. It is not a neural network. The 200 ms p95 neural inference objective remains unverified because no GPU, RF-DETR weights, or target edge device was available in the build environment.

The tracker index benchmark compares the compiled C++23 box index (`native`) with the Python grid index (`grid`) and Python brute-force index (`brute`) on 60 synthetic frames with 112 detections per frame. In five independent runs (20 timed iterations and 3 warm-up each): mean per sequence was 40.06 ms native (0.67 ms/frame, slowest sequence per-frame average 0.96 ms), 109.36 ms Python grid, and 157.00 ms brute; run-mean CV was 4.18%, 4.38%, and 4.02%. Snapshots were identical across all three backends. These are tracker-only measurements with ctypes overhead included, not neural inference or end-to-end video latency. Reproduce with `python scripts/benchmarktracker.py . 20 60 100 12 5` after `python scripts/buildcpp.py`.

See `docs/performance.md`, `benchmarks/results/cpureferencebenchmark_latest.json`, and `benchmarks/results/trackerindexbenchmark_latest.json` after running the scripts.
