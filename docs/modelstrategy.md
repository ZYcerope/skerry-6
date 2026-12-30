# Model Strategy

## Portfolio

| Task | Family | Role | Decision |
|---|---|---|---|
| Object detection | RF-DETR Nano/Small/Medium/Large | Primary detector | Adapter implemented; weights require explicit download and digest |
| Instance segmentation | RF-DETR-Seg Nano/Small/Medium/Large | Optional | Adapter surface not enabled in 0.2.25 |
| Thin surface segmentation | Compact U-Net baseline | Research baseline | Architecture implemented behind optional PyTorch |
| Surface candidate baseline | Classical dark-ridge response | Reference backend | Default deterministic path in 0.2.25 |
| Promptable segmentation | SAM 2 | Optional experiment | Planned, not bundled |
| Anomaly detection | Anomalib methods | Optional experiment | Planned, not bundled |
| Second detector comparison | D-FINE | Optional comparison | Not implemented; license review required first |
| Excluded | YOLO family / ultralytics | None | Rejected in code and manifest validation |

## RF-DETR licensing split

Verified from the official repository license table as recorded for the 2026-12-29 snapshot:

- Apache-2.0: package code, Nano, Small, Medium, Large detection models, and Seg variants.
- Roboflow Platform Model License: Atto, Femto, Pico, XL, 2XL, and NAS variants. Default adapter rejects these variants.

Any change to this table requires re-checking the official repository.

## Reference backend

The default `reference` backend is deterministic image processing. It is not a learned model, has no weights, and is clearly marked `reference_backend_not_a_trained_model` in every bundle. It exists so the pipeline, coordinate restoration, schema, and evidence export can be tested on CPU without weights.

## Model manifests

Every model requires a manifest with:

- Identifier, version, architecture family.
- Weight source URL, retrieval date, SHA-256.
- Code license and weight license as separate fields.
- Commercial status.
- Input color space, shape, normalization, interpolation.
- Output schema and label map.
- Limitations, intended domain, calibration status.

The registry never downloads weights. `model verify` checks a local cache file against the manifest digest.

## Confidence

Model scores are not calibrated probabilities by default. Calibration status is recorded. ECE, reliability bins, and selective risk are implemented in `evaluation/calibrationmetrics.py`.

## Non-claims

Generic COCO detection performance is not evidence of crack detection, pixel segmentation, or cross-site generalization.
