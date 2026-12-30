# Version 0.2.21 Audit and Verification Record

Date: 2026-12-29
Previous version: 0.2.20
Target: 0.2.21, milestone `01.0 BETA`

## Implemented and verified in this snapshot

| Item | Evidence |
|---|---|
| Video pipeline tracker wiring | `inspect_video` builds detections or anomaly regions per frame, updates `MultiObjectTracker`, and writes per-frame track IDs plus a tracking summary. |
| CLI tracker wiring | `skerry6 inspect video` exposes `--tracking/--no-tracking`, `--tracker-index`, `--iou-threshold`, `--min-hits`, and `--max-misses`; JSON output includes the tracking payload. |
| Synthetic video integration test | `tests/integration/test_video_tracking.py` creates a moving synthetic crack sequence, verifies one confirmed track with six hits, and verifies CLI JSON and tracking toggle. |
| C++ engine | `native/cpp` builds `_nativecpp.so` with g++ 13.3.0 through `scripts/buildcpp.py`; box index and greedy matcher are loaded with ctypes. |
| C++ parity | `tests/unit/test_cpp_native.py` checks C++ grid index parity with Python grid and brute force, tracker parity across all three backends, zero-threshold behavior, and forced Python fallback. |
| Box index in tracker | `MultiObjectTracker` uses the C++ grid index by default and falls back to the Python grid index or brute force; the active backend is reported. |
| Backend capability report | `probe_backends` reports the compiled C++ engine, active box index and tracker backends, and optional dependency availability. |
| Benchmark metadata | `configs/default.toml`, `configs/benchmark.toml`, `scripts/runbenchmarks.py`, and the CLI benchmark report carry distinct 0.2.21 descriptions; the reference CPU benchmark was rerun. |
| Tracker index benchmark | `scripts/benchmarktracker.py` measured C++ `native`, Python `grid`, and Python `brute` on 60 synthetic frames with 112 detections per frame: mean per sequence 59.41 ms, 131.38 ms, and 178.23 ms; snapshots identical. Tracker-only, one container run. |
| CI fixes | Python matrix builds and verifies the C++ engine; Rust jobs pin `PYO3_PYTHON` to Python 3.12; security audit documents the one unfixed Pillow advisory exception. |

## Not verified here and why

| Item | Status | Reason |
|---|---|---|
| CUDA C++ build and execution | Not compiled | No `nvcc`, CUDA toolkit, or NVIDIA GPU in the sandbox; source remains under `gpu/cuda`. |
| TensorRT, Triton GPU, cuVS, Mojo, MAX | Not available | Packages and toolchains are not installed; capability probe reports them unavailable. |
| PyAV video file decode | Not executed | PyAV is not installed; image sequences are verified. |
| RF-DETR weights and neural 200 ms p95 target | Unverified | No weights, PyTorch, GPU, or named edge device. |
| ONNX export parity | Not executed | `onnx` and `onnxruntime` are not installed. |
| Blood compiler | Not executed | Compiler absent; experiment remains isolated and unverified. |
| Python 3.15.3 | Not tested | Sandbox provides Python 3.12.3; CI matrix covers 3.11, 3.12, and 3.13. |
| Pillow advisory GHSA-rr9w-vmjp-9cg9 | Risk accepted temporarily | The audit database reports no fixed release at snapshot time; the security workflow explicitly ignores this ID so other advisories still fail the job. |

## Boundaries kept

- No claim of universal sub-200 ms latency, zero defects, or commercial model readiness.
- Blood stays isolated.
- YOLO-family models stay excluded.
- CPU import and tests do not require GPU packages.
- The Python path remains the correctness oracle for Rust and C++ paths.
