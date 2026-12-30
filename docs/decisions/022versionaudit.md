# Version 0.22.0 Audit and Verification Record

Date: 2026-12-30
Previous version: 0.2.21
Target: 0.22.0, milestone `01.0 BETA`

## Implemented and verified in this snapshot

| Item | Evidence |
|---|---|
| Tracker index benchmark | `scripts/benchmarktracker.py` runs 60 synthetic frames with 112 detections per frame through `native`, `grid`, and `brute`, checks identical final snapshots, measures between-run variance, and writes JSON reports. |
| Benchmark variance | Five independent runs (3 warm-up, 20 timed iterations each) recorded run means, standard deviation, min/max, and coefficient of variation per backend. |
| C++ engine optimization | Greedy matcher rewritten with flat cell buckets, reserved maps, numeric seen stamps, and flat match flags instead of per-query vectors and hash sets. Built as C++23 with g++ 13.3.0. |
| C++ parity | `tests/unit/test_cpp_native.py` passes: IoU, grid parity, tracker parity across `native`, `grid`, and `brute`, zero threshold, cell budget, and forced Python fallback. |
| Version alignment | Package, Rust workspace, C++ version string, configs, workflows, fixtures, docs, and tests use `0.22.0`; historical 0.2.21 release notes stay unchanged. |
| Python target metadata | Classifiers, Ruff target, mypy target, CI matrix, and release/security workflows include Python 3.15. |
| Code review cleanup | SPDX license string in `pyproject.toml`, removed unused C++ include, and documented benchmark semantics including candidate count differences. |

## Measured tracker benchmark

Environment: gVisor container, Linux 4.19.0-gvisor, x86_64, 2 logical CPUs, CPU model not exposed, no accelerator, Python 3.12.3, NumPy 2.6.0, Pillow 13.0.0, Pydantic 2.14.4, C++ engine `0.22.0` built with g++ 13.3.0. Rust extension not installed in this fresh environment.

| Backend | Mean per sequence (ms) | ms/frame | Max ms/frame | Run-mean std (ms) | CV (%) |
|---|---:|---:|---:|---:|---:|
| `native` (C++) | 40.0555 | 0.6676 | 0.9572 | 1.6732 | 4.1771 |
| `grid` (Python) | 109.3571 | 1.8226 | 2.8262 | 4.7863 | 4.3768 |
| `brute` (Python) | 156.9977 | 2.6166 | 3.3316 | 6.3141 | 4.0218 |

Final track snapshots were identical across all three backends (136 tracks). Native mean was 2.7301x faster than grid and 3.9195x faster than brute in these runs. The previous 0.2.21 native mean was 59.41 ms, so the measured improvement is about 1.48x in this environment.

## Not verified here and why

| Item | Status | Reason |
|---|---|---|
| Python 3.15 runtime | Not verified | Sandbox provides Python 3.12.3 only; 3.15 is configured in metadata, CI matrix, and workflows. |
| Full pipeline below 10 ms per frame | Not verified | The tracker update loop is 0.67 ms/frame mean, but the measured full single-image reference path is about 107 ms mean. |
| Neural 200 ms p95 target | Unverified | No RF-DETR weights, PyTorch, GPU, or named edge device. |
| CUDA, TensorRT, Triton GPU, cuVS, Mojo, MAX, ONNX Runtime, PyAV, Blood | Not available | Toolchains and packages are absent in the sandbox. |
| Thousands/millions/billions speedup | Not achieved | The measured improvement is 1.48x over the previous tracker run and 2.73x to 3.92x over the Python paths in the benchmark workload. |

## Boundaries kept

- Benchmark numbers are tracker-only, include ctypes overhead, and apply only to the stated container and synthetic workload.
- No claim of universal sub-10 ms, sub-200 ms neural latency, zero defects, or commercial model readiness.
- Blood stays isolated.
- YOLO-family models stay excluded.
- CPU import and tests do not require GPU packages.
- The Python path remains the correctness oracle for C++ paths.
