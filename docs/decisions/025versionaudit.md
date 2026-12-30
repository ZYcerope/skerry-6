# Version audit 0.2.25

Date: 2026-12-30. Milestone: `01.0 BETA`. Schema version remains `1.0.0`.

## Scope

Fast scanning and large-image update for Skerry-6. Version `0.2.25` adds native C++ image kernels, a `fast` scan preset with an explicit and recorded preview cap, larger image resource limits, and a runtime license qualification check for internet tests. No trained weights, GPU stacks, or new third-party services were added.

## Research and profiling

Web search was unavailable in the sandbox at execution time (`Web search is temporarily unavailable`). The optimization choices came from local profiling of the existing pipeline and standard image-processing techniques:

- Profiling a 2000x1500 full-color PNG in 0.2.24 showed the pure-Python connected-component loop and per-component full-mask scans dominated postprocessing (about 3.35 s of a 4.0 s run). The quality gate and tiled preprocessing also allocated multiple full-size float arrays.
- Standard techniques applied: single-pass C++ metrics, integral-image box filters, union-find connected components with per-component aggregate statistics, histogram-based quantiles, C++ RLE encoding, tiled processing with bounded parallel workers, JPEG draft decoding for preview scans, and caching per-process capability probes.
- No external benchmark result or speedup claim is borrowed from the web. All numbers below were measured locally and stored in ignored reports under `benchmarks/results/`.

## Implementation

- `native/cpp/src/imageops.cpp` adds C ABI functions for quality metrics, surface-baseline probability maps, connected-component statistics, and RLE encoding. `scripts/buildcpp.py` compiles it with the existing C++23 build. The Python reference path remains available and `SKERRY6_FORCE_PYTHON=1` forces it.
- `src/skerry6/runtime/cppbridge.py` exposes the new kernels with ctypes. `processing/quality.py`, `models/unetbaseline.py`, `vision/segmentation.py`, `vision/anomalies.py`, `vision/measurements.py`, and `pipeline/runner.py` use them with deterministic Python fallbacks.
- `InspectionConfig` adds `preset` (`fast`, `balanced`, `full`) and `scan_max_edge` (default 1600). The `fast` preset sets `preview_applied`, `preview_max_edge`, and `working_scale` in the asset record and keeps source dimensions in evidence. The `balanced` preset keeps full resolution.
- `ResourceLimits` defaults rise to 256 MiB file size, 30000x30000 dimensions, 300,000,000 pixels, and 1 GiB decoded RGB. `configs/default.toml` mirrors these values.
- CLI `skerry6 inspect image` accepts `--preset` and `--scan-max-edge`.
- `src/skerry6/datasets/licensecheck.py` adds an explicit allowlist version `1.0.0`: CC0, public domain, CC BY and CC BY-SA versions 2.0, 2.5, 3.0, 4.0. NC, ND, unknown names, and conflicting license URLs are rejected. `scripts/testinternetimages.py` runs this check at runtime on every downloaded image before processing, records the decision per image, and writes aggregate qualification counts.
- The internet script now uses relevant infrastructure search queries, filters out originals whose width is not larger than the requested thumbnail width, uses standard thumbnail widths, caps download size, avoids sleeping after the final retry, processes download and pipeline work in bounded worker threads, and no longer runs the quality gate twice per image.

## Measured results

Environment for all runs: gVisor container, Linux 4.19.0-gvisor, x86_64, 2 logical CPUs, CPU model not exposed, no accelerator, Python 3.12.3, NumPy 2.6.0, Pillow 13.0.0, Pydantic 2.14.4, C++ engine `0.2.25` built with g++ 13.3.0. The Rust extension was not installed. Raw reports are local and ignored by Git.

### Full 640x480 reference inspection path

`scripts/runbenchmarks.py . 30 3`, 640x480 synthetic RGB PNG, 3 warm-up and 30 timed iterations:

| Metric | 0.2.24 | 0.2.25 |
|---|---:|---:|
| p50 | 97.98 ms | 33.83 ms |
| p95 | 141.00 ms | 41.51 ms |
| mean | 106.77 ms | 34.69 ms |
| throughput | 9.37 images/s | 28.83 images/s |

0.2.25 stage means: decode and validate 15.21 ms, quality 9.83 ms, preprocessing 6.22 ms, inference 0.18 ms, postprocessing 2.55 ms, geospatial 0.02 ms. This is the deterministic reference baseline, not a neural model.

### Synthetic large full-color images

`scripts/benchmarklargeimages.py . 3 1`, synthetic RGB JPEG quality 90 with a dark vertical line, 1 warm-up and 3 timed iterations per size and preset:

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

The fast preset caps the analyzed working image and records the scale; it does not claim full-resolution defect sensitivity after downscaling. Balanced processes the full 48-megapixel image with tiled processing. A separate synthetic 13000x48 RGB PNG test verifies a long edge above the previous 12000 px limit. The extreme documented limits (30000x30000, 300 megapixels, 1 GiB decoded RGB) were not exercised locally because the container has 4 GiB RAM.

### Internet images: 1000 seeded Picsum thumbnails

`scripts/testinternetimages.py . --source picsum --count 1000 --workers 10 --preset fast`, 320x240 thumbnails:

- Downloaded, processed, failed: 1000 / 1000 / 0. All 1000 runtime license checks qualified under the declared Lorem Picsum/Unsplash source label.
- Total wall time: 39.01 s including network downloads, versus 78.87 s in 0.2.24. The remaining wall time is dominated by downloading 1000 images.
- Per-image pipeline latency: mean 17.87 ms, p50 15.01 ms, p95 27.79 ms, p99 50.16 ms, max 225.22 ms. In 0.2.24 the per-image values were mean 78.10 ms, p50 72.95 ms, p95 128.03 ms, p99 170.48 ms.
- All 1000 still received `request_recapture` because 320x240 is below the thin-surface resolution threshold. These are robustness and latency results, not defect accuracy.

### Internet images: Wikimedia Commons after cooldown

`scripts/testinternetimages.py . --source wikimedia --count 30 --thumb-width 1920 --workers 1 --preset fast`:

- 30 candidates collected in 1.12 s from infrastructure search terms, 30 processed, 0 failed, 0 license rejections, 30 qualified at runtime under allowlist version 1.0.0.
- Licenses: Public domain 14, CC BY-SA 4.0 7, CC BY-SA 2.0 4, CC BY-SA 3.0 4, CC BY 2.0 1.
- Recommendations on the 1600 px long-edge preview: accept 3, require_review 19, request_recapture 8.
- Per-image latency: mean 353.98 ms, p50 332.17 ms, p95 594.94 ms, p99 717.87 ms, max 729.59 ms. Total elapsed: 39.43 s with one worker and 0.5 s pacing.
- Earlier attempts at 2000 px and with original-file URLs received HTTP 429 with `Retry-After` about 30 s from Wikimedia upload servers. The script now requests a standard 1920 px thumbnail width, skips files whose original width is not larger than the requested width, and bounds retry waits. The full 1000-image Wikimedia test was not run.

### Five large internet images (4000x3000)

`scripts/testinternetimages.py . --source picsum --count 5 --image-width 4000 --image-height 3000 --workers 2`, all five processed, 0 failed, all license checks qualified:

| Preset | Working size | Total wall time | Per-image p50 | p95 |
|---|---|---:|---:|---:|
| fast | 1600x1200 | 3.67 s | 448.95 ms | 652.69 ms |
| balanced | 4000x3000 | 8.55 s | 2608.99 ms | 3227.73 ms |

The fast preset includes JPEG draft decode and resize to the preview edge. The balanced preset measures the full 12-megapixel image. These are real internet photos under the declared Lorem Picsum/Unsplash source label, not infrastructure defect ground truth.

### Tracker index rerun

`scripts/benchmarktracker.py . 20 60 100 12 5` with C++ engine `0.2.25`:

| Backend | mean per sequence | p95 per sequence | ms per frame | 5-run mean CV |
|---|---:|---:|---:|---:|
| C++ native | 44.00 ms | 55.16 ms | 0.73 | 5.28% |
| Python grid | 113.74 ms | 133.18 ms | 1.90 | 3.66% |
| Python brute | 166.71 ms | 196.82 ms | 2.78 | 6.70% |

Final track snapshots matched across all three backends. Native mean was 2.58x faster than grid and 3.79x faster than brute in this run. The matcher code was not changed in 0.2.25; the difference from the 0.2.24 run (40.06 ms native) is container run variance.

## Tests and checks performed

- New `tests/unit/test_fastscan.py` covers native quality, baseline, RLE, connected-component and stats parity with the forced Python fallback, anomaly and measurement consistency, fast preset handling of a 4000x3000 full-color image, a 13000 px wide image above the old limit, and license qualification allowlist and rejection rules.
- `tests/unit/test_cpp_native.py` checks the C++ engine version `0.2.25`.
- Local checks executed: pytest (`230 passed, 2 skipped`; the two skips are Rust extension tests because `skerry6native` is not installed), strict mypy (`Success: no issues found in 100 source files`), ruff, `scripts/checktree.py`, `scripts/checklicenses.py`, `scripts/buildcpp.py`, `git diff --check`.
- Benchmarks executed: `scripts/runbenchmarks.py . 30 3`, `scripts/benchmarkinspection.py . 15 3`, `scripts/benchmarktracker.py . 20 60 100 12 5`, `scripts/benchmarklargeimages.py . 3 1`, and the internet runs listed above.

## Not verified or limitations

- Web search was unavailable; no external research citation is claimed for this snapshot.
- No GPU, CUDA, TensorRT, Triton, Mojo, ONNX runtime, PyAV, trained weights, Rust extension, or Python 3.15 runtime was tested.
- Large-image results use synthetic images or generic Lorem Picsum photos for scaling and robustness only. They do not measure real infrastructure defect accuracy.
- The extreme configured limits (30000 px, 300 megapixels, 1 GiB decoded) were not tested; local testing covered up to 48 megapixels in balanced mode, 12 megapixels from internet photos, and a 13000 px wide synthetic dimension test.
- The fast preset downscales large inputs to the configured preview edge for speed. Evidence records `preview_applied`, `preview_max_edge`, and `working_scale`; use the balanced preset when full-resolution defect sensitivity is needed.
- Full-resolution balanced processing of an 8000x6000 image still takes about 6.5 s on this 2-vCPU container. Further full-resolution optimization remains future work.
- Wikimedia rate limits original-file downloads; the completed Wikimedia run used standard 1920 px thumbnails. A full 1000-image Wikimedia run was not attempted.
- Picsum images are generic photos under a declared Lorem Picsum/Unsplash label, not Wikimedia Commons infrastructure images and not defect ground truth.
