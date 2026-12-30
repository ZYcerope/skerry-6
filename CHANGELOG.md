# Changelog

Skerry-6 uses two separate labels:

- Product maturity milestone: `01.0 BETA`.
- Software version: `0.2.25` for the 2026-12-30 snapshot.

## Truth status

This repository was assembled as a single snapshot. It contains no Git tags or dated commits for the interval 2026-10-16 through 2026-12-30. The table below is a **reconstructed development timeline** that maps implemented and planned areas to the requested sequence. Earlier rows are not claimed as shipped releases. Only `0.2.25` corresponds to the code present in this snapshot.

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
| 0.2.21 | 2026-12-29 | Historical snapshot | Tracker wired into video pipeline and CLI, compiled C++17 box-index and matcher engine with ctypes bridge, synthetic video integration tests, backend and fallback verification, distinct GitHub/benchmark/config descriptions, CI fixes | Local Python and Rust checks pass; C++ parity and fallback tests pass; GPU and unavailable optional stacks remain unverified |
| 0.2.22 | 2026-12-30 | Snapshot, validated locally | Synthetic tracker index benchmark with 5-run variance check, optimized C++23 greedy matcher, Python 3.15 target metadata and CI matrix, version alignment | Python and C++ parity tests pass locally on Python 3.12.3; tracker benchmark mean 40.06 ms native vs 109.36 ms Python grid vs 157.00 ms brute; Python 3.15 and GPU stacks unverified locally |
| 0.2.23 | 2026-12-30 | Snapshot, validated locally | Camera-first fixed-asset inspection foundation: image quality gate with deterministic trace, photometric normalization with prediction diff, overlapping tile records and mask reconstruction, versioned defect taxonomy, Platt score calibration with sample gates, fail-closed anomaly adapter and reference baseline, defect segmenter and findings, model profile resource policy, model provenance, evidence completeness validation, GSD/uncertainty and accuracy classification, repeat-survey registration and change records, Theil-Sen/linear condition trend baselines, defect/change/latency metrics, synthetic inspection stage benchmark | Local Python 3.12.3 pytest, strict mypy, ruff, C++23 build and parity checks pass; Rust extension parity skipped because not installed; GPU, Triton, Mojo, trained weights, anomalib and Python 3.15 unverified locally |
| 0.2.24 | 2026-12-30 | Snapshot, validated locally | Project source license changed to PolyForm Noncommercial License 1.0.0 with Required Notice; explicit internet image test script for Wikimedia Commons open-license thumbnails and seeded Lorem Picsum thumbnails; offline bulk synthetic tests over 1,200 generated images plus determinism and 24-pipeline-bundle checks; local internet run processed 1,000 seeded images with 0 failures and a partial 157-image Wikimedia Commons subset before HTTP 429 rate limiting | Local pytest, strict mypy, ruff, C++23 build, tree check, license audit pass; internet runs are thumbnail robustness and latency tests only; no GPU, trained weights, Python 3.15, or full-resolution field accuracy verified |
| 0.2.25 | 2026-12-30 | Snapshot, validated locally | C++ image kernels for quality metrics, surface probability maps, connected-component statistics, and RLE encoding; fast scan preset with recorded preview cap; larger image limits up to 30000 px and 300 megapixels; runtime license qualification allowlist and enhanced internet image tests; large-image synthetic benchmark | Local pytest, mypy, ruff, C++23 build, tree and license checks; 640x480 reference path p50 33.83 ms; 1000 Picsum thumbnails p50 15.01 ms with 0 failures; Wikimedia 30/30 at 1920 px qualified and processed; five 4000x3000 internet photos processed; synthetic up to 8000x6000 measured; GPU, trained weights, Python 3.15, and extreme configured limits unverified |

## Release notes for 0.2.25

Added:

- `native/cpp/src/imageops.cpp`: C ABI kernels for image quality metrics, surface-baseline probability maps, connected-component statistics, and RLE encoding; `scripts/buildcpp.py` builds them with the existing C++23 target.
- `InspectionConfig.preset` (`fast`, `balanced`, `full`) and `scan_max_edge`; the `fast` preset records `preview_applied`, `preview_max_edge`, and `working_scale` in asset evidence. CLI `inspect image` accepts `--preset` and `--scan-max-edge`.
- `src/skerry6/datasets/licensecheck.py`: explicit license allowlist version `1.0.0` and runtime qualification for CC0, public domain, CC BY, and CC BY-SA with NC/ND, unknown, and conflicting-URL rejection.
- `scripts/benchmarklargeimages.py`: synthetic full-color large-image latency benchmark at 640x480 through 8000x6000 for fast and balanced presets.
- `tests/unit/test_fastscan.py`: C++/Python parity for quality, baseline, RLE, components, and stats; large-image fast preset; 13000 px wide image; license qualification tests.

Changed:

- `ResourceLimits` defaults raised to 256 MiB files, 30000x30000 dimensions, 300,000,000 pixels, and 1 GiB decoded RGB; `configs/default.toml` mirrors them.
- `scripts/testinternetimages.py` now runs runtime license qualification on every downloaded image, records per-image decisions and aggregate counts, uses relevant infrastructure search queries, skips originals whose width is not larger than the requested thumbnail width, uses standard thumbnail widths, caps download size, processes download and pipeline work in bounded worker threads, and avoids running the quality gate twice.
- `probe_backends` and `runtime_versions` cache their results per process. `vision.segmentation.merge_tile_probabilities` has a single-tile fast path and vectorized overlap weights; tile evaluation uses bounded parallel workers for multi-tile images.
- Version raised to `0.2.25` across Python, C++, Rust metadata and lockfile, workflows, configs, fixtures, tests, and active documentation.

Measured results:

- 640x480 reference inspection path: p50 33.83 ms, p95 41.51 ms, mean 34.69 ms, 28.83 images/s (0.2.24: p50 97.98 ms, p95 141.00 ms, mean 106.77 ms).
- 1000 seeded Picsum 320x240 thumbnails with fast preset: 1000 processed, 0 failed, total 39.01 s including downloads, per-image p50 15.01 ms, p95 27.79 ms, mean 17.87 ms (0.2.24: 78.87 s total, p50 72.95 ms).
- Wikimedia Commons after cooldown at standard 1920 px thumbnails: 30 processed, 0 failed, 30/30 runtime license checks qualified; per-image p50 332.17 ms, p95 594.94 ms.
- Five 4000x3000 Picsum photos: fast p50 448.95 ms (working 1600x1200), balanced p50 2608.99 ms (full 4000x3000).
- Synthetic large-image benchmark: 8000x6000 fast p50 358.43 ms; balanced p50 6490.97 ms.

Compatibility and limitations:

- Evidence schema remains `1.0.0`; new asset fields are additive with defaults. Python reference fallback remains available with `SKERRY6_FORCE_PYTHON=1`.
- Web search was unavailable during research; optimization choices came from local profiling and standard techniques, not external benchmark claims.
- The fast preset downscales large inputs and records that fact; it is not a claim of full-resolution defect sensitivity. Balanced full-resolution processing of a 48-megapixel image remains about 6.5 s on the 2-vCPU container.
- Extreme limits (30000 px, 300 megapixels, 1 GiB) were not exercised locally. No GPU, trained weights, Rust extension, Python 3.15, or full Wikimedia 1000-image run was verified.
- See `docs/decisions/025versionaudit.md` for full measured tables and limits.


## Release notes for 0.2.24

Added:

- `scripts/testinternetimages.py`: explicit optional network test that downloads temporary 320 px thumbnails, runs the quality gate and CPU inspection pipeline, records attribution metadata and failure codes, and deletes the images. Wikidata/Wikimedia mode filters to CC0, public domain, CC BY, and CC BY-SA with NC/ND excluded and paced requests; `--source picsum` uses seeded Lorem Picsum thumbnails for generic internet robustness and latency testing.
- `tests/unit/test_bulkimages.py`: 1,200 synthetic quality-gate cases, determinism batch, 24 full pipeline bundle completeness checks, and project license consistency checks.
- `docs/decisions/024versionaudit.md` audit record with measured internet-test counts and limitations.

Changed:

- Project source license changed from Apache-2.0 to PolyForm Noncommercial License 1.0.0. `LICENSE` contains the official plain text plus `Required Notice: Copyright 2026 Skerry-6 Maintainer`; `NOTICE`, `README.md`, `pyproject.toml`, `CITATION.cff`, `rust/Cargo.toml`, `docs/licensing.md`, `docs/modelcards.md`, and project-owned code-license metadata updated.
- Version raised to `0.2.24` across Python, C++ version string, Rust metadata, workflows, configs, fixtures, tests, and active documentation.

Compatibility:

- Third-party dependencies, model weights, and datasets keep their own licenses; no third-party license changed. Evidence schema remains `1.0.0`.
- The internet test is optional and is not part of the required test path. No internet images are committed or fetched at runtime.

Security and governance:

- Internet test images are downloaded only to a temporary directory and deleted after processing. Report metadata stays local under ignored `benchmarks/results/`. Only free-license Wikimedia Commons records or seeded Lorem Picsum thumbnails are accepted; no private images are requested.

Known limitations:

- Internet runs used 320 px thumbnails. All processed images were flagged `request_recapture` because thumbnail resolution is below the configured thin-surface resolution gate. These runs measure ingestion robustness and pipeline latency, not defect accuracy or full-resolution image quality.
- Wikimedia Commons rate-limited the sandbox with HTTP 429; the full 1,000-image Wikimedia run did not complete. The 1,000-image run used seeded Lorem Picsum thumbnails instead, and the partial 157-image Wikimedia subset is recorded locally.
- No trained weights, GPU stacks, Rust extension, Python 3.15 runtime, or licensed field dataset were verified.

Validation:

- Local Python 3.12.3 and g++ 13.3.0: pytest, strict mypy, ruff, repository tree check, license audit, C++23 build, synthetic stage benchmark, and the 1,000-image internet robustness run executed; see `docs/decisions/024versionaudit.md`.


Added:

- Camera-first fixed-infrastructure inspection modules inside existing folders: quality gate with deterministic processing trace and task recommendations, photometric normalization with original/derived digests and prediction-difference checking, repeat-survey phase-correlation registration with registered/uncertain/failed states, tile records with inverse mapping and deterministic mask reconstruction, versioned 14-label visual defect taxonomy, score calibration with insufficient-sample gates and ECE/Brier/reliability bins, reference anomaly baseline and fail-closed anomalib adapter, defect segmenter and `DefectFinding` records, deterministic model profiles and resource selection, model provenance builder, evidence completeness validation, GSD and metric uncertainty propagation, relative-versus-absolute accuracy classification, control-point validation, fixed-asset change records with registration gating, Theil-Sen and linear condition-trend baselines with mandatory human review, and defect/change/latency metrics.
- Public evidence models in `evidence/records.py`: `InspectionRequest`, `ImageQualityReport`, `DefectFinding`, `AssetChangeRecord`, `ConditionTrendEstimate`, `ModelProvenance`, and `GeospatialEvidence`; `EvidenceBundleModel` remains backward compatible.
- `scripts/benchmarkinspection.py` and synthetic CPU stage benchmark results documented in `docs/performance.md`.
- Documentation: `docs/inspectionquality.md`, `docs/modelcards.md`, `docs/licensing.md`, and `docs/decisions/023versionaudit.md`.

Changed:

- Version raised to `0.2.23` across Python, C++, Rust metadata, workflows, configs, fixtures, tests, and active docs. C++ engine rebuilt with `g++ -std=c++23` and reports version `0.2.23`.
- Pipeline quality record now includes the extended quality signals, reason codes, calibration status, and processing trace; model provenance is attached to bundles.

Security:

- Anomalib adapter fails closed without an injected validated scorer and declared threshold provenance. Evidence validation rejects incomplete bundles and contradictory CRS metadata. Quality gate exposes explicit rejection reason codes before inference.

Compatibility:

- Evidence schema version remains `1.0.0`; new quality and bundle fields are additive. Python requirement remains `>=3.11` with 3.15 target metadata. Rust and C++ public functions keep existing signatures.

Documentation:

- Model cards record intended tasks, non-goals, missing checkpoint digests, license status, and unverified stacks. No trillion-per-millisecond, crack-depth, subsurface, or structural-safety claim is made.

Known limitations:

- Reference baselines are not trained neural models. RF-DETR, anomalib/EfficientAD/PatchCore/FastFlow/PaDiM, SAM 2, and DINOv3 were not installed, evaluated, or licensed for shipment locally; no weights are bundled.
- GPU stacks (CUDA, TensorRT, Triton, Mojo), Rust extension, Python 3.15, and real-world infrastructure datasets remain unverified in the local sandbox.
- Registration is translation-only; condition trends and calibration are validated on synthetic/unit fixtures only and require domain validation. Human review is mandatory for consequential findings.
- Stage benchmark numbers are single-run synthetic CPU measurements on an unnamed container and do not measure neural inference or field accuracy.

Validation:

- Local Python 3.12.3 and g++ 13.3.0: pytest, strict mypy, ruff, repository tree check, license audit, C++23 build, and synthetic benchmark all executed; see `docs/decisions/023versionaudit.md`.


Added:

- `scripts/benchmarktracker.py`: deterministic 60-frame synthetic tracker benchmark comparing C++ `native`, Python `grid`, and Python `brute`, checking identical final snapshots, and measuring between-run variance over repeated runs.
- `docs/decisions/022versionaudit.md` audit record for this snapshot.

Changed:

- Software version raised to 0.2.22 for the 2026-12-30 snapshot across Python, Rust, C++, manifests, workflows, fixtures, tests, and docs; 0.2.21 release notes remain historical.
- C++ engine built with `-std=c++23` using g++ 13.3.0; the greedy matcher uses flat cell buckets, reserved maps, seen stamps, and flat match flags instead of per-query vectors and hash sets. Parity with the Python grid and brute-force paths is preserved.
- Python 3.15 added to package classifiers, Ruff target, mypy target, CI matrix, and release/security workflows. The package still requires Python >=3.11; local validation ran on Python 3.12.3 because a 3.15 interpreter is not available in the sandbox.
- Tracker benchmark measured over 5 independent runs (20 timed iterations and 3 warm-up each, 60 frames, 112 detections per frame): mean per sequence 40.06 ms native C++ (0.67 ms/frame, slowest sequence per-frame average 0.96 ms, run-mean CV 4.18%), 109.36 ms Python grid (CV 4.38%), and 157.00 ms brute (CV 4.02%); snapshots identical; native mean 2.73x faster than grid and 3.92x faster than brute. Tracker-only measurement with ctypes overhead included; not neural or end-to-end video latency.

Known limitations at 0.2.22:

- Speedup is a measured 1.48x over the previous 0.2.21 tracker run in this environment, not thousands, millions, or billions of times faster.
- Tracker per-frame mean is below 1 ms in this workload, but the full single-image pipeline remains above 10 ms and the 200 ms p95 neural objective remains unverified.
- Python 3.15.3 was not available locally; validation ran on Python 3.12.3.
- CUDA, TensorRT, Triton GPU, cuVS, Mojo, MAX, ONNX Runtime, PyAV, RF-DETR weights, and Blood remain unavailable or unverified in this environment.
- Pillow 13.0.0 has advisory GHSA-rr9w-vmjp-9cg9 with no fixed release at snapshot time; the security workflow ignores only this ID.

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
