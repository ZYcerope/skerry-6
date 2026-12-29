# Data Contracts

Schema version: `1.0.0`. Breaking changes require a version bump and migration notes.

## Evidence bundle

Required fields:

| Field | Type | Meaning |
|---|---|---|
| `schema_version` | string | `1.0.0` |
| `bundle_id` | string | 32 hex chars derived from asset, model, and config digests |
| `software_version` | string | `0.2.21` |
| `product_milestone` | string | `01.0 BETA` |
| `task` | string | `surface_segmentation`, `object_detection`, or `quality_only` |
| `asset` | object | Immutable source identity and metadata |
| `quality` | object | Signals, warnings, thresholds, task recommendations |
| `preprocessing` | object | Transform identifier and ordered operations |
| `model` | object | Backend, identifier, weight digest, calibration status |
| `geospatial` | object | Association result or unavailable reason codes |

Additional fields: `detections`, `segmentation`, `anomalies`, `measurements`, `human_review_status`, `warnings`, `non_claims`, `config_digest`, `runtime`, `processing_timestamps`, `output_hashes`.

Validation rejects missing required fields, unknown schema versions, incomplete asset or model blocks, and prohibited structural claims.

## Box convention

Half-open pixel coordinates `[x_min, y_min, x_max, y_max)` with positive area. Invalid or non-finite boxes raise typed errors. Clipping records whether a box changed. Normalized boxes lie in `[0, 1]`.

## Masks

Binary masks are stored as run-length encoding with row-major flat order:

```json
{"size": [height, width], "counts": [run, run, ...], "starts_with": false}
```

Counts must sum to `height * width`. Decoding rejects inconsistent payloads.

## Anomaly records

Each region contains `component`, `label`, `candidate_class`, `anomaly_score`, `area_pixels`, `bbox_xyxy`, `human_review_status`, and `claim_scope` (`visual_indicator_only`).

## Measurements

Always include `measurement_basis`. Metric conversion is `unavailable` without a positive scale and provenance. When available it is marked `estimated` with `scale_provenance`.

## Geospatial association

| Field | Meaning |
|---|---|
| `available` | Whether association is defensible |
| `status` | `estimated` or `unavailable` |
| `reason_codes` | Stable machine-readable reasons when unavailable |
| `crs` | EPSG identifier |
| `accuracy_type` | For example `estimated_horizontal` |
| `uncertainty` | Horizontal and vertical uncertainty with method |
| `transform_chain` | Ordered CRS transform steps |
| `control_provenance` | Control or checkpoint source |

## Image metadata record

Contains `asset_id`, `source_name`, `sha256`, `format`, file and pixel dimensions, EXIF orientation, working dimensions, color space, dtype, camera fields, timestamp with timezone status, GPS, and metadata warnings. GPS is a camera position, not an object coordinate.

## Model manifest

See `src/skerry6/models/manifests.py`. Extra fields are rejected. Architecture family containing `yolo` or `ultralytics` is rejected.

## Dataset card

See `src/skerry6/datasets/manifests.py`. Non-commercial license tokens (`NC`, `NONCOMMERCIAL`) are detected and blocked from commercial training.

## Evaluation report

Contains `report_schema_version`, `evaluation_type`, `code_version`, optional dataset and split hash, hardware, metrics, and `report_digest`.

## Benchmark report

Contains boundary, image digest, workload, timings, percentiles, throughput, runtime versions, hardware, and explicit target verification state.
