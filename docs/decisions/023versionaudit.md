# Version audit 0.2.23

Date: 2026-12-30. Milestone: `01.0 BETA`. Schema version remains `1.0.0`.

## Scope

Additive camera-first infrastructure inspection foundation implementing the v0.2.23 addendum within the existing repository tree. No top-level directories, UI, dashboards, background services, or moving-entity tracking features were added. Existing tracking code is unchanged and is not expanded toward moving-entity trajectories; repeat-survey comparison of fixed assets is the temporal capability added in this release.

## Added in code

- `processing/quality.py`: deterministic quality vector, warning/reason codes, task gates, calibration status, processing trace; wired into the pipeline while keeping prior quality keys.
- `processing/photometric.py`: deterministic normalization with original/derived digests and prediction-difference tolerance.
- `processing/registration.py`: phase-correlation translation registration for fixed-asset repeat surveys with registered/uncertain/failed states and no forced alignment.
- `processing/tiling.py`: tile records with inverse mapping, bounds-checked crops, source mask placement, deterministic reconstruction, coverage helpers.
- `models/taxonomy.py`: 14-label visual taxonomy with inclusion, exclusion, borderline, materials, and non-claims.
- `models/calibration.py`: Platt score calibration fit, insufficient-sample gates, ECE/Brier/reliability bins, artifact validation.
- `models/anomalyadapter.py`: reference anomaly baseline and fail-closed anomalib adapter requiring injected validated scorer and threshold provenance.
- `models/defectsegmenter.py`: taxonomy-checked segmenter, mask normalization, severity screening, `DefectFinding` records.
- `models/modelprofile.py`: deterministic model profiles and resource policy with no silent resolution downgrade.
- `models/provenance.py`: model provenance builder and manifest adapter.
- `geospatial/uncertainty.py`, `accuracy.py`, `change.py`, `trend.py`: GSD and uncertainty propagation, relative/absolute accuracy classification, control-point validation, repeat-survey change classes, Theil-Sen and linear trend baselines with gates and mandatory human review.
- `geospatial/crs.py`: CRS metadata and contradiction validation without changing existing transform API.
- `evidence/records.py`: `InspectionRequest`, `ImageQualityReport`, `DefectFinding`, `AssetChangeRecord`, `ConditionTrendEstimate`, `ModelProvenance`, `GeospatialEvidence`; `EvidenceBundleModel` accepts optional provenance and findings with backward-compatible defaults.
- `evidence/validation.py`: completeness, provenance, calibration, and CRS checks.
- `evaluation/defectmetrics.py`, `changemetrics.py`, `latencymetrics.py`: pixel/boundary/skeleton/width/false-positive metrics, registration/change metrics, percentile/stage latency summaries.
- `scripts/benchmarkinspection.py`: synthetic CPU stage benchmark.
- Unit tests: `test_qualitygates.py`, `test_photometric_registration.py`, `test_models_calibration_adapters.py`, `test_geospatial_survey.py`, `test_inspection_metrics_evidence.py`.

## Changed

- Version `0.2.22` to `0.2.23` across package, C++ version string, Rust workspace metadata, workflows, configs, fixtures, tests, and active documentation.
- C++ engine rebuilt with `g++ -std=c++23`; version string reports `0.2.23`.
- Pipeline quality record uses the extended quality report; model provenance is attached to bundles.
- Documentation added: `docs/inspectionquality.md`, `docs/modelcards.md`, `docs/licensing.md`, and updates to README, CHANGELOG, performance, geospatial, benchmarks, and configs.

## Verification performed

- Local environment: Python 3.12.3, g++ 13.3.0, Linux gVisor container CPU, no accelerator.
- `scripts/buildcpp.py` built `src/skerry6/_nativecpp.so` with `-std=c++23`.
- `pytest` passed all tests; Rust parity tests remained skipped because the Rust extension was not installed in the local virtual environment.
- `mypy` strict passed; `ruff` passed; `scripts/checktree.py` passed; `scripts/checklicenses.py` passed.
- `scripts/benchmarkinspection.py . 15 3` measured synthetic stage latency; results recorded in `docs/performance.md` and the local ignored JSON report.

## Not implemented or not verified

- No trained RF-DETR, U-Net, EfficientAD, PatchCore, FastFlow, PaDiMo, SAM 2, or DINOv3 weights, datasets, or inference runs. Adapters are contracts and reference baselines only.
- No CUDA, TensorRT, Triton, Mojo, or Rust extension run in this environment. GPU/Triton/Mojo paths remain optional and unverified.
- No real-world accuracy, field imagery, or licensed infrastructure dataset evaluation.
- Python 3.15 interpreter was not available; metadata targets it, local run used 3.12.3.
- GitHub Actions status was not checked from this sandbox.
- Registration is translation-only and heuristic; rotation/scale/perspective registration and full SLAM-style alignment are out of scope.
- Score calibration, condition trend, and quality thresholds are tested on synthetic/unit fixtures only and require domain validation before operational use.
