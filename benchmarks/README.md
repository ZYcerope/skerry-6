# Benchmarks

Definitions, hardware manifests, and raw result metadata live here. Raw result files under `benchmarks/results/` are local measurements and are ignored by Git; only committed definitions and summaries belong in the repository.

## Benchmark classes

| Class | Boundary | Command |
|---|---|---|
| Model only | Prepared tensor to raw output | Not available without a neural backend |
| Inference path | Preprocessing, model, decoding | Not available without a neural backend |
| Full inspection | Decode through evidence assembly | `python scripts/runbenchmarks.py . 30 3` |
| Elevated resolution | Tiled high-resolution path and fast preset | `python scripts/benchmarklargeimages.py . 3 1` |
| Tracker index backends | Tracker update loop on synthetic detections | `python scripts/benchmarktracker.py . 20 60 100 12` |

## Honest status

The only measured result for 0.2.25 is the deterministic reference surface baseline on a container CPU. It is not a neural network. The 200 ms p95 neural inference objective remains unverified because no GPU, RF-DETR weights, or target edge device was available in the build environment.

The 0.2.25 rerun of the tracker index benchmark compares the compiled C++23 box index (`native`) with the Python grid index (`grid`) and Python brute-force index (`brute`) on 60 synthetic frames with 112 detections per frame. In five independent runs (20 timed iterations and 3 warm-up each): mean per sequence was 44.00 ms native (0.73 ms/frame), 113.74 ms Python grid, and 166.71 ms brute; run-mean CV was 5.28%, 3.66%, and 6.70%. Snapshots were identical across all three backends. Matcher code is unchanged from 0.2.24, so the difference from the earlier run is container variance. These are tracker-only measurements with ctypes overhead included, not neural inference or end-to-end video latency. Reproduce with `python scripts/benchmarktracker.py . 20 60 100 12 5` after `python scripts/buildcpp.py`.

See `docs/performance.md`, `benchmarks/results/cpureferencebenchmark_latest.json`, and `benchmarks/results/trackerindexbenchmark_latest.json` after running the scripts.

## Inspection stage benchmark (v0.2.25)

`scripts/benchmarkinspection.py` measures synthetic 640x480 CPU latency for the image quality gate, photometric normalization with prediction diff, repeat-survey registration, tiling reconstruction, defect metrics, and condition trend estimation. It reports p50, p90, p95, p99, max, sample count, Python/NumPy/OS/CPU metadata, and writes `benchmarks/results/inspectionbenchmark_latest.json`.

Run with `.venv/bin/python scripts/benchmarkinspection.py . 15 3`. The fixture is synthetic; results validate pipeline behavior only. They are not real-world inspection accuracy and not GPU inference latency.

## Large image benchmark (v0.2.25)

`scripts/benchmarklargeimages.py` generates temporary synthetic full-color RGB JPEG quality 90 images with a dark vertical line at 640x480, 2000x1500, 4000x3000, and 8000x6000, then measures 1 warm-up and 3 timed iterations for the `fast` and `balanced` presets. It records working dimensions, preview flags, latency percentiles, and stage means in `benchmarks/results/largeimagebenchmark_latest.json` (ignored by Git). Measured 0.2.25 p50: 640x480 21-23 ms; 2000x1500 245 ms fast / 318 ms balanced; 4000x3000 266 ms fast / 1461 ms balanced; 8000x6000 358 ms fast / 6491 ms balanced. Synthetic results validate performance and scaling only, not defect accuracy.

Run with `.venv/bin/python scripts/benchmarklargeimages.py . 3 1`.

## Internet image test (v0.2.25)

`scripts/testinternetimages.py` explicitly queries the Wikimedia Commons API for openly licensed infrastructure images using runtime license qualification (`src/skerry6/datasets/licensecheck.py`, allowlist version `1.0.0`: CC0, public domain, CC BY 2.0/2.5/3.0/4.0, CC BY-SA 2.0/2.5/3.0/4.0; NC, ND, unknown, and conflicting URLs rejected), downloads temporary thumbnails into a temporary directory, runs the full CPU inspection pipeline, records attribution metadata, per-image license decisions, and failure codes, then deletes the images. Images are never committed or fetched at runtime.

Run with `.venv/bin/python scripts/testinternetimages.py . --count 1000 --workers 8` (default Wikimedia mode) or `--source picsum --preset fast` for seeded Lorem Picsum images. The Wikimedia mode supports `--thumb-width` (the 0.2.25 run used standard 1920 px thumbnails), and Picsum mode supports `--image-width` and `--image-height`. The local report is written to `benchmarks/results/internetimagestest_latest.json` unless `--report` is set (ignored by Git). Results apply to the downloaded resolution and are not a real-world accuracy evaluation. Only run this script where network access is allowed and respect source rate limits.
