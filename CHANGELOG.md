# Changelog

Skerry-6 uses two separate labels:

- Product maturity milestone: `01.0 BETA`.
- Software version: `0.2.21` for the 2026-12-29 snapshot.

## Truth status

This repository was assembled as a single snapshot. It contains no Git tags or dated commits for the interval 2026-10-16 through 2026-12-29. The table below is a **reconstructed development timeline** that maps implemented and planned areas to the requested sequence. Earlier rows are not claimed as shipped releases. Only `0.2.21` corresponds to the code present in this snapshot.

## Version history

| Version | Date | Status | Additions | Validation |
|---|---|---|---|---|
| 0.1.1 | 2026-10-16 | Planned milestone | Repository foundation, package scaffold, typed errors | Not applicable |
| 0.1.2 | 2026-10-19 | Planned milestone | Safe image ingestion and limits | Covered by 0.2.20 tests |
| 0.1.3 | 2026-10-22 | Planned milestone | Metadata, orientation, color conventions | Covered by 0.2.20 tests |
| 0.1.4 | 2026-10-25 | Planned milestone | Frame quality signals | Covered by 0.2.20 tests |
| 0.1.5 | 2026-10-28 | Planned milestone | Calibration records | Covered by 0.2.20 tests |
| 0.1.6 | 2026-10-31 | Planned milestone | Tiling and coordinate restoration | Covered by 0.2.20 tests |
| 0.1.7 | 2026-11-03 | Planned milestone | RF-DETR adapter and license table | Adapter tested; weights not verified |
| 0.1.8 | 2026-11-06 | Planned milestone | Detection schema and postprocessing | Covered by 0.2.20 tests |
| 0.1.9 | 2026-11-09 | Planned milestone | Segmentation interface and U-Net architecture | Architecture only; no checkpoint |
| 0.1.10 | 2026-11-12 | Planned milestone | Dataset cards and grouped split checks | Covered by 0.2.20 tests |
| 0.1.11 | 2026-11-15 | Planned milestone | Rust core tiling and geometry | 12 Rust tests pass |
| 0.1.12 | 2026-11-18 | Planned milestone | PyO3 extension and parity tests | Extension built, parity tests pass |
| 0.1.13 | 2026-11-21 | Planned milestone | Bounded frame ingestion | Image sequences tested; PyAV optional |
| 0.1.14 | 2026-11-24 | Planned milestone | Geospatial CRS and association contracts | Covered by 0.2.20 tests |
| 0.1.15 | 2026-11-27 | Planned milestone | Evidence manifest and export | Covered by 0.2.20 tests |
| 0.2.1 | 2026-11-30 | Planned milestone | End-to-end single-image pipeline | Implemented in 0.2.20 |
| 0.2.2 | 2026-12-03 | Planned milestone | Benchmark harness | Implemented in 0.2.20 |
| 0.2.3 | 2026-12-06 | Planned milestone | Tile merge and anomaly regions | Covered by 0.2.20 tests |
| 0.2.4 | 2026-12-09 | Planned milestone | ONNX export contracts | Contract only; not executed |
| 0.2.5 | 2026-12-12 | Planned milestone | TensorRT contract | Contract only; not executed |
| 0.2.6 | 2026-12-15 | Planned milestone | Generalization evaluation | Implemented in 0.2.20 |
| 0.2.7 | 2026-12-18 | Planned milestone | Rust performance utilities | Native tiling integrated |
| 0.2.8 | 2026-12-20 | Planned milestone | Model registry and digest verification | Implemented in 0.2.20 |
| 0.2.9 | 2026-12-22 | Planned milestone | Blood manifest experiment | Written; compiler absent; unverified |
| 0.2.10 | 2026-12-24 | Planned milestone | Security limits and dependency review | Limits tested; audits scripted |
| 0.2.11 | 2026-12-26 | Planned milestone | Geometry and uncertainty documentation | Documentation present |
| 0.2.12 | 2026-12-27 | Planned milestone | Expanded integration and regression tests | Tests present |
| 0.2.13 | 2026-12-28 | Planned milestone | Compatibility matrix update | Tested with Python 3.12.3; see docs |
| 0.2.14 | 2026-12-28 | Planned milestone | README architecture refresh and registers | Documentation present |
| 0.2.20 | 2026-12-29 | Snapshot, validated locally | Deterministic multi-object tracker, tracking metrics, bounded buffer pool, brute-force and grid box indexes, lazy accelerator capability report, optional `gpu/` source track, `.gitattributes` language rules | Python and Rust suites rerun after the upgrade; see release notes below |
| 0.2.21 | 2026-12-29 | Snapshot, validation in progress | Tracker wired into video pipeline and CLI, compiled C++17 box-index and matcher engine with ctypes bridge, synthetic video integration tests, backend and fallback verification, distinct GitHub/benchmark/config descriptions, CI fixes | Local Python and Rust checks pass; C++ parity and fallback tests pass; GPU and unavailable optional stacks remain unverified |

## Release notes for 0.2.21

Added:

- Video pipeline tracking: `inspect_video` updates `MultiObjectTracker` on each frame using detections or anomaly regions and returns per-frame `track_ids` plus a `tracking` summary.
- CLI tracking flags: `skerry6 inspect video` accepts `--tracking/--no-tracking`, `--tracker-index native|grid|brute`, `--iou-threshold`, `--min-hits`, and `--max-misses`.
- C++17 engine under `native/cpp/`: exact grid box index, IoU, deterministic greedy matcher, C ABI, and ctypes bridge in `skerry6.runtime.cppbridge`.
- Build helper `scripts/buildcpp.py` and install-time build hook for `_nativecpp.so`.
- Tracker config options for index backend, cell size, and cell budget; active backend reported in tracker and video output.
- Integration test for a synthetic moving crack video and CLI tracking JSON/toggle test.
- Native C++ parity tests, zero-threshold test, cell budget test, and forced Python fallback test.
- `native/cpp/README.md`, `experiments/README.md`, and `docs/decisions/021versionaudit.md`.
- Language badges with logos in `README.md` for Python, C++, Rust, CUDA, Shell, and Mojo.

Changed:

- Software version raised to 0.2.21 across Python, Rust, manifests, workflows, fixtures, tests, and docs; 0.2.20 release notes remain historical.
- `configs/default.toml`, `configs/benchmark.toml`, the benchmark script, and CLI benchmark reports carry distinct descriptions and 0.2.21 metadata.
- `probe_backends` reports the compiled C++ engine and active box index and tracker backends.
- Reference CPU benchmark rerun: p50 97.98 ms, p95 141.00 ms, mean 106.77 ms on the same container CPU class.
- CI builds and verifies the C++ engine, pins `PYO3_PYTHON` for Rust jobs, and keeps the unfixed Pillow advisory explicitly documented.

Known limitations at 0.2.21:

- CUDA, TensorRT, Triton GPU, cuVS, Mojo, MAX, ONNX Runtime, PyAV, and Blood were not available in the build environment.
- RF-DETR weights, neural latency, and the 200 ms p95 neural objective remain unverified.
- Pillow 13.0.0 has advisory GHSA-rr9w-vmjp-9cg9 with no fixed release at snapshot time; the security workflow ignores only this ID.

## Release notes for 0.2.20

Added:

- `skerry6.tracking.tracker`: `MultiObjectTracker` with time-aware velocity prediction, IoU gating, class-aware matching, `tentative`/`confirmed`/`lost`/`terminated` lifecycle, deterministic assignment, and no track ID reuse.
- `skerry6.evaluation.trackingmetrics`: `evaluate_tracking` with MOTA, IDF1, identity switches, and per-frame matching.
- `skerry6.runtime.buffers`: `BoundedBufferPool` with lease objects, buffer reuse, `reject` and `block` backpressure, timeout accounting, and double-release protection.
- `skerry6.geometry.spatialindex`: `BruteForceBoxIndex` and `GridBoxIndex` with candidate parity tests and a cell budget.
- `skerry6.runtime.accelerators`: lazy capability report for CUDA, TensorRT, Triton, cuVS, Mojo, and ONNX Runtime. `skerry6 system info` now includes it.
- Optional accelerator path under `gpu/`: CUDA C++ kernel source, Triton kernel with tested NumPy CPU reference, and a Mojo prototype.
- `.gitattributes` to keep GitHub language statistics focused on source code.
- `docs/tracking.md` and `docs/decisions/020versionaudit.md`.

Changed:

- Software version raised from 0.2.15 to 0.2.20 in Python, Rust, manifests, workflows, tests, and docs.
- Optional backend probe lists `tensorrt`, `triton`, `cuvs`, and `mojo`.

Known limitations at 0.2.20:

- CUDA, Triton GPU execution, Mojo, and Blood were not compiled or executed in the build environment.
- Arrow, DataFusion, DuckDB, cuVS, ONNX runtime, and TensorRT integrations are not present.
- Python 3.15.3 was not available; validation ran on Python 3.12.3.

## Known gaps at 0.2.20

- RF-DETR weights not downloaded or verified; neural latency unmeasured.
- PyTorch, OpenCV, GDAL, PyAV, and Blood were not installed in the build environment.
- No held-out real-world dataset evaluation.
- 200 ms p95 neural inference objective unverified.
