# SKERRY-6

**Camera-First Computer Vision and Geospatial Evidence Engine**

[![Python](https://img.shields.io/badge/Python-3776AB?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)
[![C++](https://img.shields.io/badge/C%2B%2B-00599C?style=flat-square&logo=cplusplus&logoColor=white)](https://isocpp.org/)
[![Rust](https://img.shields.io/badge/Rust-000000?style=flat-square&logo=rust&logoColor=white)](https://www.rust-lang.org/)
[![CUDA](https://img.shields.io/badge/CUDA-76B900?style=flat-square&logo=nvidia&logoColor=white)](https://developer.nvidia.com/cuda-toolkit)
[![Shell](https://img.shields.io/badge/Shell-4EAA25?style=flat-square&logo=gnubash&logoColor=white)](https://www.gnu.org/software/bash/)
[![Mojo](https://img.shields.io/badge/Mojo-FF4F00?style=flat-square&logo=modular&logoColor=white)](https://www.modular.com/mojo)

| Field | Value |
|---|---|
| Software version | `0.2.25` |
| Product maturity milestone | `01.0 BETA` |
| Snapshot date | `2026-12-30` |
| Primary languages | Python, Rust, and C++ |
| Optional accelerator sources | CUDA, Triton, Shell, and Mojo |
| Experimental language | Blood (optional, pre-alpha, not verified in this snapshot) |
| Project status | Research and development; CPU vertical slice tested |
| Maintainer | One primary maintainer |

[Architecture](docs/architecture.md) · [Data contracts](docs/dataformat.md) · [Tracking](docs/tracking.md) · [Performance](docs/performance.md) · [Model strategy](docs/modelstrategy.md) · [Geospatial](docs/geospatial.md) · [Changelog](CHANGELOG.md) · [Roadmap](docs/roadmap.md)

## Overview

Skerry-6 turns camera imagery into structured, traceable, reviewable visual evidence. It accepts still images, bounded video frames, camera metadata, calibration records, and optional pose and CRS context. It emits machine-readable evidence bundles that link the original asset, quality signals, preprocessing, model provenance, candidate observations, image-space measurements, and geospatial association when that association is defensible.

The repository is a library and command-line tool. It has no graphical user interface, web interface, or mobile interface.

## Why Skerry-6 exists

Inspection imagery is easy to capture and hard to defend. A dark line can be a crack, a joint, a shadow, a seam, or a compression artifact. A GPS tag locates the camera, not the defect. A model score is not a calibrated probability. Skerry-6 makes these distinctions explicit in code, schemas, and output records instead of hiding them.

## Product scope and boundaries

Supported:

- One local RGB image in a tested format, with resource limits and immutable source identity.
- Bounded decoding and frame selection for video files through optional PyAV, or for local image sequences.
- Sequence-local multi-object tracking wired into the video pipeline and CLI, with a C++ grid box index and deterministic Python fallback.
- Frame quality assessment with task-specific recommendations.
- Overlap-aware tiling with deterministic source-coordinate restoration.
- Deterministic reference surface baseline for candidate visible surface anomalies.
- Optional RF-DETR adapter, optional compact U-Net architecture, optional ONNX/TensorRT export contracts.
- Detection, segmentation, calibration, and generalization metrics.
- Deterministic multi-object tracking with MOTA and IDF1 metrics, plus brute-force, Python grid, and compiled C++ grid box candidate indexes.
- Bounded frame buffer pool with leases and explicit backpressure.
- Lazy accelerator capability report for CUDA, TensorRT, Triton, cuVS, Mojo, and ONNX Runtime.
- Camera calibration records, distortion models, pose transforms, and image-to-plane geometry.
- CRS validation, CRS transforms, and pixel-to-world association only when every prerequisite exists.
- Evidence bundles, content hashes, and GeoJSON export when a geospatial association is available.

Not supported or intentionally excluded:

- Flight control, drone autopilot, mission planning, camera actuation, collision avoidance, targeting, or any weapon-related capability.
- Structural safety certification, crack depth, material strength, subsurface measurement, or engineering condition grades.
- Metric measurements from a single uncalibrated image without a documented scale basis.
- YOLO-family models or the ultralytics package.
- A graphical, web, or mobile user interface.
- Automatic network download of weights or datasets.

## Supported inputs and outputs

| Input | Support | Notes |
|---|---|---|
| PNG, JPEG, TIFF, WebP | Implemented | Signature checked before decode; EXIF orientation applied to a working copy only |
| HEIC, RAW, thermal formats | Not supported | Would require an explicit adapter |
| Video file | Optional | Requires PyAV; bounded queue, stride, and frame limits |
| Local image sequence | Implemented | Deterministic ordinal order; timeline is ordinal, not wall-clock |
| Calibration JSON | Implemented | Pydantic-validated record with reprojection statistics |
| Camera pose and CRS context | Implemented | Required for geospatial association; otherwise unavailable reason codes |
| Model manifest | Implemented | License fields, digest, and commercial status |
| Dataset card | Implemented | License allowlist and commercial-use enforcement |

Outputs: JSON evidence bundle (`schema_version` `1.0.0`), optional GeoJSON for valid geospatial results, RLE-encoded segmentation masks inside the bundle, evaluation reports, and benchmark reports.

## Capability status

| Capability | Status | Evidence |
|---|---|---|
| Safe still-image ingestion | Implemented | Unit tests: limits, signatures, EXIF orientation, corrupted streams |
| Video frame decoding | Implemented for image sequences; video file optional via PyAV | Integration tests cover sequences; PyAV not installed in this snapshot |
| Video tracking pipeline and CLI | Implemented | Synthetic moving-crack integration test and CLI JSON test pass |
| C++ box index and native tracker assignment | Implemented and compiled with g++ 13.3 | Native, Python grid, and brute-force parity tests pass |
| Frame quality assessment | Implemented | Unit and regression tests for blur, exposure, glare, contrast, resolution |
| Overlap-aware tiling and coordinate restoration | Implemented; Rust-accelerated | Python and Rust parity tests; seam regression test |
| Candidate surface anomaly analysis | Implemented with deterministic reference baseline | Synthetic fixtures; not a trained neural model |
| RF-DETR object detection | Experimental, not verified | Adapter and license table tested; package and weights absent |
| Compact U-Net segmentation | Experimental, architecture only | Builds only when PyTorch is installed; no trained checkpoint |
| ONNX / TensorRT export | Planned contracts, not verified | Contract builders and parity helper tested; no export executed |
| Camera calibration records | Implemented | Schema validation and distortion round-trip tests |
| Geospatial association | Experimental | Available only with validated calibration, pose, plane, CRS, uncertainty, and control provenance |
| Python/Rust acceleration | Experimental | Rust crate tests pass; PyO3 extension built and parity tested |
| C++ acceleration | Implemented for box index, tracker matching, quality metrics, surface baseline, connected components, and RLE | Shared library built from `native/cpp/`, loaded with ctypes, Python fallback parity tested |
| Blood metadata experiment | Optional experimental, unverified | Compiler absent; script skips with explicit status |
| 200 ms p95 neural inference target | Unverified | No GPU, target device, or RF-DETR weights available |
| Reference baseline CPU latency | Measured on container CPU | 640x480 single image: p50 33.83 ms, p95 41.51 ms, mean 34.69 ms (see [docs/performance.md](docs/performance.md)) |
| Fast scan preset and large images | Implemented | `--preset fast` with recorded preview cap; tested on 4000x3000, 8000x6000, and a 13000 px wide image; balanced keeps full resolution |
| Tracker index backends | Measured on synthetic frames | Mean per 60-frame sequence: 40.06 ms C++ native (0.67 ms/frame), 109.36 ms Python grid, 157.00 ms brute; identical snapshots; 5-run CV about 4% (see [docs/performance.md](docs/performance.md)) |
| Python target | 3.15 configured | Classifiers, Ruff/mypy target, and CI matrix include 3.15; local verification ran on Python 3.12.3 |

## Architecture

```mermaid
flowchart TD
    A[Camera image or video] --> B[Asset validation]
    B --> C[Metadata and quality checks]
    C --> D[Camera calibration context]
    D --> E[Preprocessing and tiling]
    E --> F[RF-DETR detection]
    E --> G[Surface segmentation]
    F --> H[Output normalization]
    G --> H
    H --> I[Pixel coordinate restoration]
    I --> J{Trusted pose and scene geometry?}
    J -->|Available| K[Geospatial association]
    J -->|Unavailable| L[Image-space evidence only]
    K --> M[Evidence manifest]
    L --> M
    M --> N[JSON and geospatial export]
```

```mermaid
flowchart LR
    PY[Python package skerry6] --> REF[Pure-Python reference path]
    PY --> NTV[skerry6native PyO3 extension]
    NTV --> CORE[skerry6core Rust crate]
    PY --> CPP[native C++ box index and tracker matcher]
    PY -. optional .-> BLD[experiments/bloodmanifest]
    REF --> OUT[Evidence bundle]
    NTV --> OUT
    CPP --> OUT
```

## Model strategy and licenses

| Task | Model family | Status | Code license | Weight license | Limit |
|---|---|---|---|---|---|
| Object detection | RF-DETR Nano/Small/Medium/Large | Experimental adapter | Apache-2.0 | Apache-2.0 (official table) | Generic COCO detector; not trained on surface anomalies |
| Object detection | RF-DETR Atto/Femto/Pico/XL/2XL/NAS | Disabled by default | Apache-2.0 | Roboflow Platform Model License | Commercial self-hosting requires review |
| Thin surface segmentation | Compact U-Net baseline | Experimental architecture | PolyForm-Noncommercial-1.0.0 | Project-owned | No trained checkpoint |
| Surface candidate baseline | Deterministic ridge baseline | Implemented reference | PolyForm-Noncommercial-1.0.0 | Not applicable | Classical image processing, not a learned model |
| Promptable refinement | SAM 2 | Planned optional | Apache-2.0 | Apache-2.0 | Not bundled, not evaluated |
| Anomaly detection | Anomalib baselines | Planned optional | Apache-2.0 | Per-checkpoint audit | Not bundled, not evaluated |
| Excluded | YOLO family / ultralytics | Not supported | Not applicable | Not applicable | Rejected by manifest policy |

<details>
<summary>Full Python module map</summary>

| Path | Responsibility |
|---|---|
| `src/skerry6/cli.py` | Command-line entry point |
| `src/skerry6/config/settings.py` | Typed configuration and resource limits |
| `src/skerry6/io/imageinput.py` | Safe image loading and immutable identity |
| `src/skerry6/io/metadatareader.py` | Signature, EXIF, GPS, and timestamp parsing |
| `src/skerry6/io/videoinput.py` | Bounded frame decoding and timestamp diagnostics |
| `src/skerry6/io/assetstore.py` | Immutable local asset copy |
| `src/skerry6/camera/calibration.py` | Calibration schema, validation, resolution scaling |
| `src/skerry6/camera/distortion.py` | Brown-Conrady and fisheye point distortion |
| `src/skerry6/camera/pose.py` | Rigid transforms, composition, inversion, Euler |
| `src/skerry6/camera/geometry.py` | Rays, projection, ray-plane intersection, footprint |
| `src/skerry6/processing/orientation.py` | EXIF orientation mapping |
| `src/skerry6/processing/color.py` | Explicit RGB/BGR, dtype, and normalization boundaries |
| `src/skerry6/processing/framequality.py` | Blur, exposure, glare, contrast, task recommendations |
| `src/skerry6/processing/tiling.py` | Deterministic tile planning and coordinate mapping |
| `src/skerry6/processing/transforms.py` | Letterbox and resize with inverse mapping |
| `src/skerry6/vision/detection.py` | Detection schema and backend protocol |
| `src/skerry6/vision/postprocess.py` | Box validation, clipping, NMS, tile restoration |
| `src/skerry6/vision/segmentation.py` | Masks, RLE, connected components, tile blending |
| `src/skerry6/vision/anomalies.py` | Candidate region extraction and review status |
| `src/skerry6/vision/measurements.py` | Image-space measurements and scale-gated metric conversion |
| `src/skerry6/models/manifests.py` | Model manifest validation and license allowlist |
| `src/skerry6/models/registry.py` | Local registry and weight digest verification |
| `src/skerry6/models/rfdetradapter.py` | RF-DETR adapter and variant license table |
| `src/skerry6/models/unetbaseline.py` | Compact U-Net architecture and deterministic baseline |
| `src/skerry6/models/export.py` | Export contracts and parity helper |
| `src/skerry6/geospatial/crs.py` | CRS parsing and transforms |
| `src/skerry6/geospatial/transforms.py` | Transform chains and uncertainty formatting |
| `src/skerry6/geospatial/association.py` | Association with explicit unavailable reasons |
| `src/skerry6/geospatial/geometry.py` | Polygon and point helpers |
| `src/skerry6/geospatial/vector.py` | GeoJSON feature construction |
| `src/skerry6/geospatial/raster.py` | Raster bounds record |
| `src/skerry6/evidence/records.py` | Typed evidence records |
| `src/skerry6/evidence/manifests.py` | Bundle identity and validation |
| `src/skerry6/evidence/hashing.py` | SHA-256 and canonical JSON digests |
| `src/skerry6/evidence/export.py` | Atomic JSON export and GeoJSON conversion |
| `src/skerry6/datasets/manifests.py` | Dataset card and commercial enforcement |
| `src/skerry6/datasets/splits.py` | Site-grouped split leakage checks |
| `src/skerry6/datasets/integrity.py` | Exact and perceptual duplicate checks |
| `src/skerry6/datasets/annotations.py` | COCO annotation validation |
| `src/skerry6/evaluation/detectionmetrics.py` | AP, mAP, precision, recall, confusion |
| `src/skerry6/evaluation/segmentationmetrics.py` | Dice, IoU, boundary F1, false positives per megapixel |
| `src/skerry6/evaluation/calibrationmetrics.py` | ECE and selective risk |
| `src/skerry6/evaluation/generalization.py` | Stratified and domain-gap analysis |
| `src/skerry6/evaluation/reports.py` | Machine-readable evaluation reports |
| `src/skerry6/runtime/backends.py` | Capability probing |
| `src/skerry6/runtime/cppbridge.py` | ctypes bridge to the compiled C++ box index and matcher |
| `src/skerry6/runtime/buffers.py` | Bounded buffer pool with leases and backpressure |
| `src/skerry6/runtime/accelerators.py` | Lazy accelerator capability report |
| `src/skerry6/geometry/spatialindex.py` | Brute-force, Python grid, and C++-backed grid box indexes |
| `src/skerry6/tracking/tracker.py` | Deterministic sequence-local multi-object tracker |
| `src/skerry6/evaluation/trackingmetrics.py` | MOTA, IDF1, and identity switch metrics |
| `src/skerry6/runtime/native.py` | Rust extension bridge with Python fallback |
| `src/skerry6/runtime/memory.py` | Memory budget checks |
| `src/skerry6/runtime/device.py` | Device selection |
| `src/skerry6/runtime/batching.py` | Bounded batching and backpressure plan |
| `src/skerry6/pipeline/runner.py` | Image and video inspection orchestration |
| `src/skerry6/utils/errors.py` | Typed error taxonomy and exit codes |

</details>

<details>
<summary>Rust workspace</summary>

| Crate | Responsibility |
|---|---|
| `rust/skerry6core` | Deterministic tiling, geometry, and mask RLE utilities with unit tests |
| `rust/skerry6python` | PyO3 extension `skerry6native` exposing small functions to Python |

The Python fallback is the reference implementation. `plan_tiles` in Python uses the Rust implementation when `skerry6native` is importable and `SKERRY6_FORCE_PYTHON` is not set. The active backend is reported in every bundle.

</details>

<details>
<summary>C++ workspace</summary>

| Path | Responsibility |
|---|---|
| `native/cpp/include/skerry6/boxindex.hpp` | Box, grid index, and greedy assignment interfaces |
| `native/cpp/src/boxindex.cpp` | Exact grid box index, IoU, and deterministic greedy matching |
| `native/cpp/src/nativecpp.cpp` | C ABI exported for ctypes loading |
| `scripts/buildcpp.py` | Builds the shared library for the Python package |

When a C++17 compiler is available, the install and CI build `skerry6/_nativecpp.so` (or the platform equivalent). When it is unavailable, `GridBoxIndex` and `MultiObjectTracker` use the Python reference path. Set `SKERRY6_FORCE_PYTHON=1` to force the fallback. The active backend is reported by `skerry6 system info` and by video tracking output.

</details>

<details>
<summary>Blood experiment</summary>

`experiments/bloodmanifest/` contains an isolated manifest validator experiment for Blood 0.0.26. It is not imported by the package and has no network, crypto, or TLS use. The compiler was not present in the build environment, so `scripts/checkblood.sh` reports an explicit skipped experimental status. See [experiments/bloodmanifest/README.md](experiments/bloodmanifest/README.md).

</details>

## Quickstart, CPU only

```bash
python -m venv .venv
. .venv/bin/activate
pip install -e ".[development]"
python scripts/buildcpp.py
skerry6 --version
skerry6 system info --json
python -m pytest
```

## Optional extras

```bash
pip install -e ".[geospatial]"   # pyproj for CRS pairs beyond built-in transforms
pip install -e ".[detection]"    # rfdetr package; weights still require explicit license review
pip install -e ".[training]"     # torch and safetensors for the U-Net architecture
pip install -e ".[export]"       # onnx and onnxruntime for export work
```

Optional Rust extension:

```bash
pip install maturin
cd rust/skerry6python && maturin develop --release
```

## One image example

```bash
skerry6 inspect image photo.jpg --output evidence.json
skerry6 inspect image photo.jpg --task object_detection --json
skerry6 quality image photo.jpg
```

```python
from skerry6.config.settings import InspectionConfig
from skerry6.pipeline.runner import inspect_image

result = inspect_image("photo.jpg", InspectionConfig(), output_path="evidence.json")
print(result.bundle["bundle_id"], result.bundle["anomalies"]["summary"])
```

## Video frame example

```bash
skerry6 inspect video frames_dir --stride 2 --max-frames 25 --output-dir evidence_dir
skerry6 --json inspect video frames_dir --max-frames 25 --tracker-index native --iou-threshold 0.3 --min-hits 2 --max-misses 2
```

```python
from skerry6.pipeline.runner import inspect_video

result = inspect_video("frames_dir", output_dir="evidence_dir", stride=2, max_frames=25)
print(result.frame_count, result.errors, result.tracking["total_track_count"])
```

Use `--no-tracking` to disable tracking. Frames include `track_ids`, and the result includes a `tracking` payload with tracks, lifecycle counts, index backend, and configuration.

## Output schema example

```json
{
  "schema_version": "1.0.0",
  "bundle_id": "40c491b69de76239b23c179fb1af94a9",
  "software_version": "0.2.25",
  "product_milestone": "01.0 BETA",
  "task": "surface_segmentation",
  "asset": {
    "asset_id": "c5448bce045b0ac14f6b426779c5a2e1e83025cf7c48d0f453a1825d5046bac6",
    "source_name": "crack.png",
    "sha256": "c5448bce045b0ac14f6b426779c5a2e1e83025cf7c48d0f453a1825d5046bac6",
    "source_width": 640,
    "source_height": 480,
    "working_width": 640,
    "working_height": 480,
    "exif_orientation": 1,
    "orientation_applied": false,
    "color_space": "RGB",
    "metadata_quality": "ok"
  },
  "quality": {
    "status": "ok",
    "warnings": [],
    "task_assessment": {"surface_segmentation": {"recommendation": "accept", "reasons": []}}
  },
  "model": {
    "backend": "reference_surface_baseline",
    "identifier": "reference_surface_baseline@1",
    "weight_digest": null,
    "calibrated_probability": false
  },
  "detections": [],
  "segmentation": {"class_id": 0, "label": "crack_candidate", "threshold": 0.5, "area_pixels": 1080, "rle": {"size": [480, 640], "counts": [], "starts_with": false}},
  "anomalies": {"regions": [], "summary": {"candidate_count": 1, "human_review_status": "pending_review", "interpretation": "candidate_visible_anomaly_requires_human_review"}},
  "measurements": {"available": true, "measurement_basis": "image_space_pixels", "metric_measurement": null},
  "geospatial": {"available": false, "status": "unavailable", "reason_codes": ["missing_calibration", "missing_camera_pose"], "geometry": null, "crs": null},
  "human_review_status": "pending_review",
  "non_claims": ["Image-derived observations are candidate visual indicators for human review."],
  "output_hashes": {"bundle_content": "8b2e564911a72e1a5deaf7ac64d12a3b74b1023dd503ec21f2d3b8edc7ea1fb8"}
}
```

The example is shortened; RLE counts are omitted here. See [docs/dataformat.md](docs/dataformat.md) for the full contract.

## Performance methodology and measured results

Measured results for 0.2.25 include the full inspection path of the deterministic reference baseline on a 2-vCPU container (`Linux 4.19.0-gvisor`, CPU model not exposed), 640x480 PNG, batch size 1, 3 warm-up iterations, 30 timed iterations, plus synthetic stage latency for the quality gate, photometric normalization, repeat-survey registration, tiling reconstruction, defect metrics, and condition trend (see [docs/performance.md](docs/performance.md)).

| Metric | 0.2.24 | 0.2.25 |
|---|---:|---:|
| p50 | 97.98 ms | 33.83 ms |
| p90 | 131.65 ms | 38.78 ms |
| p95 | 141.00 ms | 41.51 ms |
| p99 | 147.42 ms | 41.69 ms |
| min / max | 87.49 / 147.42 ms | 30.35 / 41.69 ms |
| mean | 106.77 ms | 34.69 ms |
| throughput | 9.37 images/s | 28.83 images/s |
| slowest stage mean | postprocessing 47.28 ms, preprocessing 31.23 ms | decode and validate 15.21 ms, quality 9.83 ms |

Reproduce with `python scripts/runbenchmarks.py . 30 3`. This result is **not** a neural inference measurement. The 200 ms p95 objective for RF-DETR or any trained model remains **unverified**.

A second benchmark compares the tracker box index backends on 60 synthetic frames with 112 detections per frame, 3 warm-up and 20 timed iterations per run, repeated in 5 independent runs on the same container CPU:

| Backend | Mean per sequence | p95 per sequence | ms per frame | Max ms/frame | Run-mean CV |
|---|---|---|---|---|---|
| C++ `native` | 44.00 ms | 55.16 ms | 0.73 | 1.00 | 5.28% |
| Python `grid` | 113.74 ms | 133.18 ms | 1.90 | 2.50 | 3.66% |
| Python `brute` | 166.71 ms | 196.82 ms | 2.78 | 3.78 | 6.70% |

Final track snapshots matched across all three backends. The `native` mean was 2.58x faster than `grid` and 3.79x faster than `brute` in this rerun; matcher code is unchanged from 0.2.24, so the difference from the earlier run is container variance. These measurements cover only the tracker update loop on synthetic detections, include ctypes overhead, and are not end-to-end video or neural latency. Reproduce with `python scripts/buildcpp.py` and `python scripts/benchmarktracker.py . 20 60 100 12 5`. See [docs/performance.md](docs/performance.md).

## Research datasets and license status

| Dataset | Reported license | Commercial status | Use in repository |
|---|---|---|---|
| Concrete Crack Segmentation Dataset (Ozgenel, 2019) | CC-BY-4.0 | Approved, conditional on source verification | Card only, not bundled |
| Image-PointClouds Multimodal Crack Segmentation (Xu, 2025) | CC-BY-4.0 | Approved, conditional on source verification | Card only, not bundled |
| SDNET2018 | CC-BY-4.0 per institutional record | Approved, conditional on source verification | Card only, not bundled |
| MVTec AD | CC-BY-NC-SA-4.0 | Prohibited | Literature only |
| UAVid | Reported CC-BY-NC-SA-4.0 | Prohibited | Literature only |

See [research/datasetregister.md](research/datasetregister.md) and [docs/datasetgovernance.md](docs/datasetgovernance.md).

## Security and privacy notes

- Inputs are bounded by file size, dimensions, pixel count, and decoded bytes.
- Signatures are checked before decode; corrupt streams fail with typed errors.
- Evidence files are written atomically.
- No telemetry and no automatic upload.
- Logs avoid image contents and full tensor data; CLI errors report stage and codes.
- Do not attach private site imagery to issues or fixtures.

See [SECURITY.md](SECURITY.md) and [docs/architecture.md](docs/architecture.md).

## Roadmap and changelog

- [CHANGELOG.md](CHANGELOG.md) lists the planned release sequence from 0.1.1 through 0.2.25 with truthful status.
- [docs/roadmap.md](docs/roadmap.md) lists work beyond 0.2.25.

## Citation and license

Project source is PolyForm Noncommercial 1.0.0. It permits noncommercial purposes only. Component licenses differ for third-party code, weights and datasets; see [LICENSE](LICENSE), [NOTICE](NOTICE), [docs/licensing.md](docs/licensing.md) and [CITATION.cff](CITATION.cff).

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md). The repository has one primary maintainer. Report bugs with synthetic or licensed fixtures only.

## v0.2.24 inspection foundation

This release extends the existing modules for camera-first inspection of fixed infrastructure assets. It adds an image quality gate with deterministic trace and task recommendations, photometric normalization with prediction-difference tolerance, overlapping tile records with inverse mapping and deterministic mask reconstruction, a versioned 14-label visual defect taxonomy, score calibration with insufficient-sample gates, a reference anomaly baseline and fail-closed anomalib adapter, a defect segmenter and `DefectFinding` records, deterministic model profile selection, model provenance, evidence completeness validation, ground sampling distance and uncertainty propagation, relative-versus-absolute accuracy classification, repeat-survey registration and `AssetChangeRecord` comparison, Theil-Sen and linear condition-trend baselines with mandatory human review, and defect/change/latency metrics. See [docs/inspectionquality.md](docs/inspectionquality.md), [docs/modelcards.md](docs/modelcards.md), [docs/licensing.md](docs/licensing.md), and [docs/decisions/023versionaudit.md](docs/decisions/023versionaudit.md).

No trained weights, accelerators, GPU stacks, or real-world infrastructure datasets were available locally. The reference baselines are deterministic screening tools, not certified inspection models. Repeat-survey comparison applies to fixed assets only; moving-entity tracking and trajectory prediction are not added. All consequential findings require qualified human review.

## License and internet image tests (v0.2.24)

Skerry-6 source is licensed under the PolyForm Noncommercial License 1.0.0. Commercial use is not permitted. The `Required Notice: Copyright 2026 Skerry-6 Maintainer` line and the license URL are kept in `LICENSE` and `NOTICE`. Third-party dependencies, weights, and datasets keep their own licenses.

`tests/unit/test_bulkimages.py` runs the quality gate over 1,200 generated synthetic images, a determinism batch, 24 full pipeline bundle checks, and license consistency checks without network access. `scripts/testinternetimages.py` is an optional explicit network test for internet images: Wikimedia Commons mode filters to libre licenses (CC0, public domain, CC BY, CC BY-SA; NC and ND excluded), while `--source picsum` uses seeded Lorem Picsum images. It downloads temporary images, records failure, license qualification, and latency data in ignored local reports, and deletes the images. No images are committed or fetched at runtime. Internet runs measure ingestion robustness and latency only; low-resolution thumbnails trigger `request_recapture` on processed images and do not measure defect accuracy. See [docs/decisions/024versionaudit.md](docs/decisions/024versionaudit.md) for measured counts and limits.

## Fast scanning and large images (v0.2.25)

Version 0.2.25 focuses on scan speed, large full-color images, and runtime license checks:

- New C++ image kernels in `native/cpp/src/imageops.cpp` for quality metrics, surface-baseline probability maps, connected-component statistics, and RLE encoding. The Python reference path remains and is tested for parity with `SKERRY6_FORCE_PYTHON=1`.
- `InspectionConfig(preset="fast")` caps the analyzed working image at `scan_max_edge` (default 1600 px), records `preview_applied`, `preview_max_edge`, and `working_scale` in asset evidence, and keeps source dimensions. `balanced` keeps full resolution; `full` is accepted as an explicit full-resolution preset. CLI: `skerry6 inspect image photo.jpg --preset fast --scan-max-edge 1600`.
- Resource limits now allow files up to 256 MiB, dimensions up to 30000x30000, 300,000,000 pixels, and 1 GiB decoded RGB. Tested locally on synthetic 4000x3000 and 8000x6000 images, on five 4000x3000 internet photos, and on a 13000x48 image above the previous width limit; extreme configured limits were not exercised.
- Measured speed: 640x480 reference path p50 33.83 ms and p95 41.51 ms (formerly 97.98 ms and 141.00 ms); 1000 seeded 320x240 internet thumbnails p50 15.01 ms and p95 27.79 ms with 0 failures; 8000x6000 full-color synthetic image with fast preset p50 358 ms; balanced full-resolution 8000x6000 p50 6.49 s; five 4000x3000 internet photos p50 449 ms fast and 2.61 s balanced on the 2-vCPU container.
- `src/skerry6/datasets/licensecheck.py` provides an explicit license allowlist (version `1.0.0`) and the internet test script runs the qualification check at runtime on every downloaded image, records the result per image, and rejects NC, ND, unknown, or conflicting-license records. The Wikimedia Commons run after cooldown processed 30/30 standard 1920 px thumbnails with 0 failures and 30/30 qualified licenses.

See [docs/performance.md](docs/performance.md) and [docs/decisions/025versionaudit.md](docs/decisions/025versionaudit.md) for full tables, commands, and limitations. These measurements are CPU-only, synthetic or generic internet images, and not a neural inference or defect-accuracy claim.
