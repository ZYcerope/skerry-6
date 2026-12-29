# Version 0.2.20 Audit and Scope Decision

Date: 2026-12-29
Previous baseline: 0.2.15
Target: 0.2.20, milestone `01.0 BETA`

## Baseline observed

- Python tests passed before the upgrade: 173.
- Rust workspace tests passed before the upgrade: 12.
- Python in the build environment: 3.12.3. Rust: 1.101.0.
- Installed packages: numpy, pillow, pydantic, pytest, ruff, mypy, hypothesis, maturin.
- No NVIDIA GPU, CUDA toolkit, TensorRT, Triton, PyTorch, OpenCV, PyAV, PyProj, DuckDB, pyarrow, DataFusion bindings, Mojo, or Blood compiler in the build environment.
- The requested snapshot names Python 3.15.3, CUDA 13.5.1, TensorRT 11.5.1, Triton 3.9.0, cuVS 26.12.00, Mojo 1.3.0, and MAX 26.8. These were not installable or verifiable here. The package keeps `requires-python >=3.11` and was validated on Python 3.12.3.

## Implemented in 0.2.20

- Version bump across Python package, Rust workspace, manifests, tests, and docs.
- Deterministic multi-object tracker with time-aware motion, gating, lifecycle, and no ID reuse: `skerry6.tracking.tracker`.
- Tracking metrics with MOTA, IDF1, and identity switches: `skerry6.evaluation.trackingmetrics`.
- Bounded buffer pool with leases, counters, and reject or block backpressure: `skerry6.runtime.buffers`.
- Exact brute-force and grid candidate box indexes with parity tests: `skerry6.geometry.spatialindex`.
- Lazy accelerator capability probe for CUDA, TensorRT, Triton, cuVS, Mojo, and ONNX Runtime: `skerry6.runtime.accelerators`, included in `skerry6 system info`.
- Optional accelerator source tree under `gpu/` with a tested Triton CPU reference and source-only CUDA and Mojo prototypes.
- Repository `.gitattributes` so GitHub language statistics count source code and not documentation or generated data.

## Not implemented and why

| Requested item | Status | Reason |
|---|---|---|
| TensorRT runtime and engine validation | Not implemented | No TensorRT, CUDA, GPU, or pybind runtime in environment |
| DataFusion and Arrow evidence store | Not implemented | No Rust Arrow or DataFusion packages installed; adding unverified dependency graph would break reproducibility |
| DuckDB optional store | Not implemented | DuckDB not installed |
| cuVS vector search | Not implemented | No GPU, no cuVS |
| Triton GPU execution | Source only, CPU reference tested | Triton and PyTorch not installed |
| CUDA C++ build | Source only | `nvcc` and CUDA toolkit absent |
| Mojo and MAX | Source only | Toolchain absent |
| ONNX export parity | Not executed | onnx and onnxruntime not installed |
| RF-DETR weights and 200 ms p95 target | Unverified | Weights not downloaded; no GPU |

## Boundaries kept

- No claim of zero defects, universal sub-200 ms latency, or commercial model readiness.
- No YOLO dependency.
- Blood remains isolated and unverified.
- Default install remains CPU-only and in-process.
