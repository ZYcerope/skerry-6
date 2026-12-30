# Inspection quality, tiling, and defect evidence (v0.2.25)

## Scope

Skerry-6 v0.2.25 is a camera-first inspection core for fixed infrastructure assets. It turns permitted images and survey records into reviewable visual evidence. It is not a flight controller, navigation stack, surveillance platform, or safety-certification tool. It does not infer identity, track or predict moving people or vehicles, or measure crack depth, subsurface condition, or structural capacity from ordinary RGB images.

## Image quality gate

`skerry6.processing.quality.assess_image_quality` returns a deterministic quality vector, warning codes, reason codes, task-specific recommendations, and a processing trace. Measured signals include:

- dimensions, short edge, megapixels, and defect-margin pixels;
- Laplacian variance, Tenengrad energy, and gradient anisotropy as blur and possible motion-blur indicators;
- median-absolute-deviation high-pass noise estimate;
- 8x8 block-boundary discontinuity as a compression-artifact indicator;
- luminance percentiles, dark/bright clipping fractions, glare fraction, contrast, and illumination range;
- color-balance ratio;
- optional ground sampling distance and declared calibration status.

Recommendations are task-specific (`object_detection`, `surface_segmentation`, `quality_only`). Thresholds are in `QualityThresholds` and must be calibrated for camera, material, capture distance, resolution, lighting, and target defect size. A single sharpness score is not a universal acceptance threshold. The pipeline keeps the existing `quality` record keys and adds `recommendation`, `reason_codes`, `calibration_status`, and `processing_trace`.

Since v0.2.25, the quality metrics run in a C++ kernel when the compiled engine is available, with a tested Python fallback (`SKERRY6_FORCE_PYTHON=1`). `InspectionConfig(preset="fast")` caps the analyzed working image at `scan_max_edge` (default 1600 px) and records `preview_applied`, `preview_max_edge`, and `working_scale` in asset evidence. Recommendations then describe the working preview. Use `preset="balanced"` for full-resolution tiled analysis of large images. Resource limits allow up to 30000x30000 dimensions, 300,000,000 pixels, and 1 GiB decoded RGB; these extreme limits were not exercised locally.

## Photometric normalization

`skerry6.processing.photometric` provides deterministic grayscale conversion, gamma correction, local illumination flattening, 3x3 median denoising, and a prediction-difference check. Each operation returns a record with original and derived digests, `invents_detail: false`, and `original_preserved: true`. The original image remains the evidence source. `compare_predictions` reports changed, created, and removed mask pixels and flags normalization that substantially alters predictions.

## High-resolution tiling

`skerry6.processing.tiling` now provides:

- `tile_record`: source dimensions, tile origin, crop size, overlap, resize scale, valid area, and explicit inverse coordinate mapping;
- `crop_tile`: bounds-checked crop extraction;
- `tile_mask_to_source`: exact placement of a tile mask on the source canvas;
- `reconstruct_tile_masks`: deterministic `max` or `mean` reconstruction over overlapping tiles;
- `tiles_covering_point` and `coverage_fraction`.

Tile coordinates remain `xyxy_half_open_pixels`. Tests cover edge tiles, out-of-bounds rejection, coverage, and overlap reconstruction.

## Defect taxonomy and segmentation

`skerry6.models.taxonomy` defines versioned visual labels (`crack_visible`, `crack_network_visible`, `spalling_visible`, `scaling_visible`, `surface_corrosion_stain`, `coating_failure_visible`, `moisture_stain_visible`, `efflorescence_visible`, `exposed_aggregate_visible`, `joint_sealant_failure_visible`, `surface_deformation_visible`, `vegetation_intrusion_visible`, `drainage_obstruction_visible`, `unknown_surface_anomaly`). Each label records inclusion, exclusion, borderline guidance, suitable materials, and visual-only status.

`skerry6.models.defectsegmenter.DefectSegmenter` wraps the deterministic reference baseline or an injected scorer, validates labels, normalizes masks, produces `SegmentationMask` output, and emits `DefectFinding`-compatible records with raw score, optional calibrated score, severity screening category, and provenance. `skerry6.models.anomalyadapter` contains the uncalibrated reference anomaly baseline and a fail-closed anomalib adapter that requires an injected validated scorer and declared threshold provenance. Anomaly scores are not defect probabilities unless calibrated on a representative labeled validation set.

## Score calibration

`skerry6.models.calibration.fit_score_calibration` fits a Platt logistic calibration on held-out scores and labels. Below the minimum sample gate or with a single class, it returns `insufficient_samples` with identity behavior and warning codes. Reports include expected calibration error, Brier score, and reliability bins. Raw and calibrated scores are kept separate in `DefectFinding`.

## Resource policy and model provenance

`skerry6.models.modelprofile` provides deterministic model profiles and `select_profile`. It considers task, experimental status, minimum input short edge, memory budget, resolution floor, and required minimum defect pixels. If no profile meets the quality requirement, it returns `unsupported` with reason codes. It does not silently lower resolution below the claimed inspection capability.

`skerry6.evidence.records.ModelProvenance` and `skerry6.models.provenance.build_model_provenance` record architecture, version, optional checkpoint digest, code and weight licenses, source repository, dataset manifest, preprocessor version, export format, precision, quantization calibration reference, commercial review status, and taxonomy version. `skerry6.evidence.validation` checks evidence completeness, model provenance, calibration state, CRS validity, and non-claims.

## Metrics

- `skerry6.evaluation.defectmetrics`: pixel precision/recall, Dice, IoU, boundary F1, skeleton continuity F1, false-positive rate on clean surfaces, and minimum visible defect width with optional ground sampling distance.
- `skerry6.evaluation.changemetrics`: registration quality gates and repeat-survey mask change metrics.
- `skerry6.evaluation.latencymetrics`: p50, p90, p95, p99, max, min, mean, standard deviation, sample count, and per-stage summaries.

## Known limitations

- The reference baseline is not a trained neural model. RF-DETR, anomalib/EfficientAD, SAM 2, DINOv3, and other candidate stacks were not installed or evaluated locally.
- No trained checkpoint or commercial weight is bundled. Model cards describe intended use and license status only.
- Registration currently estimates translation only by phase correlation; rotation, scale, and perspective changes are reported as unreliable rather than forced.
- Condition trends are statistical baselines with mandatory human review; they are decision-support evidence only.
- Motion-blur and compression indicators are heuristic signals, not calibrated models.
- Python 3.15 target metadata exists, but local validation ran on Python 3.12.3.
