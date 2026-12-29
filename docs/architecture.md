# Architecture

## System shape

Skerry-6 is a modular monolith: one Python package with explicit internal boundaries, one Rust workspace, one isolated Blood directory, tests, documentation, and research registers. It is not a microservice collection.

## Data flow

```mermaid
flowchart TD
    A[Image or frame] --> B[Signature and limit validation]
    B --> C[Metadata and orientation]
    C --> D[Frame quality]
    D --> E[Tile planning]
    E --> F[Reference baseline or RF-DETR]
    F --> G[Box or mask postprocessing]
    G --> H[Source-coordinate restoration]
    H --> I{Valid pose, plane, CRS, uncertainty?}
    I -->|yes| J[Geospatial association]
    I -->|no| K[Image-space evidence with reason codes]
    J --> L[Evidence bundle]
    K --> L
    L --> M[Atomic JSON or GeoJSON export]
```

## Layer responsibilities

| Layer | Package | Entry points | Boundary |
|---|---|---|---|
| Ingestion | `io` | `load_image`, `decode_frames`, `read_image_metadata` | Untrusted media enters here only |
| Camera | `camera` | `CameraCalibration`, `RigidTransform`, `pixel_to_world_on_plane` | Geometry math with explicit units and frames |
| Processing | `processing` | `assess_frame_quality`, `plan_tiles`, `letterbox_image` | Transform provenance, no hidden edits to originals |
| Vision | `vision` | `Detection`, `SegmentationMask`, `restore_tile_detections` | Stable output schemas |
| Tracking | `tracking` | `MultiObjectTracker`, `TrackerConfig` | Sequence-local IDs and explicit lifecycle states |
| Geometry | `geometry` | `BruteForceBoxIndex`, `GridBoxIndex` | Broad-phase candidates only; exact checks follow |
| Models | `models` | `ModelRegistry`, `RFDetrAdapter`, `ClassicalSurfaceBaseline` | License and digest checks before loading |
| Geospatial | `geospatial` | `parse_crs`, `associate_pixel_points` | Refuses association when prerequisites are missing |
| Evidence | `evidence` | `validate_bundle`, `export_bundle` | Stable schema and atomic writes |
| Runtime | `runtime` | `probe_backends`, `probe_accelerators`, `native_plan_tiles`, `BoundedBufferPool` | Optional dependency isolation and bounded buffers |
| Pipeline | `pipeline` | `inspect_image`, `inspect_video` | Orchestration without model internals |

## Language boundary

- Python is the reference implementation and public API.
- Rust owns deterministic tiling in the hot path through `skerry6native`; Python is the fallback and correctness oracle.
- C++ owns box-index broad phase, IoU, and tracker matching in `native/cpp`; the shared library is optional and the Python grid and brute-force paths are the fallback and oracle.
- The Rust extension returns plain tuples and values. It never retains Python-owned memory.
- Blood is isolated under `experiments/bloodmanifest` and is not imported by Python or Rust.
- Optional accelerator sources under `gpu/` are not imported by the CPU package. CUDA and Mojo files are source only and unverified; the Triton CPU reference is tested.

## Failure behavior

- Invalid media raises typed `SkerryError` subclasses with stable codes and exit codes.
- A failed pipeline stage does not write a partial bundle.
- Missing geospatial prerequisites return `available: false` with `reason_codes`.
- Missing optional dependencies raise typed errors only when the feature is requested.

## Error codes

| Code | Exit code |
|---|---|
| `SKERRY_INPUT_INVALID` | 2 |
| `SKERRY_FORMAT_UNSUPPORTED` | 2 |
| `SKERRY_RESOURCE_LIMIT` | 2 |
| `SKERRY_CALIBRATION_INVALID` | 3 |
| `SKERRY_TRANSFORM_INVALID` | 4 |
| `SKERRY_MODEL_ERROR` | 5 |
| `SKERRY_LICENSE_REJECTED` | 6 |
| `SKERRY_EVIDENCE_INVALID` | 7 |
| `SKERRY_GEOSPATIAL_INVALID` | 8 |
| `SKERRY_DATASET_INVALID` | 9 |
| `SKERRY_PIPELINE_ERROR` | 10 |
| `SKERRY_INTERNAL_ERROR` | 70 |

## CLI

```bash
skerry6 inspect image PATH [--output FILE] [--task ...] [--backend ...]
skerry6 inspect video PATH [--stride N] [--max-frames N] [--output-dir DIR] [--tracking|--no-tracking] [--tracker-index native|grid|brute]
skerry6 quality image PATH
skerry6 calibrate validate FILE
skerry6 model list
skerry6 model verify MANIFEST
skerry6 dataset validate MANIFEST
skerry6 evaluate detection CONFIG
skerry6 evaluate segmentation CONFIG
skerry6 benchmark inference CONFIG
skerry6 evidence export MANIFEST --format json|geojson --output FILE
skerry6 export evidence MANIFEST --output FILE.geojson
skerry6 system info
```

Global flag `--json` emits machine-readable results on stdout. Logs go to stderr.
