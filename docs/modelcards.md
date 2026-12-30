# Model cards (v0.2.25)

No trained model checkpoint is shipped in this repository. The cards below describe the reference baselines present in the code and the candidate models that are gated by license review and explicit model manifests. No accuracy claim is made for infrastructure defects.

## Reference surface baseline

- Intended task: visible surface-candidate segmentation and detection for the deterministic CPU reference path.
- Non-goals: crack depth, subsurface condition, material strength, structural safety, moving-entity tracking, identity.
- Architecture: local-contrast dark-ridge response with a logistic map (`skerry6.models.unetbaseline.ClassicalSurfaceBaseline`), plus a local-deviation reference anomaly baseline.
- Source repository: local code only.
- Checkpoint digest: none; no weights.
- Code license: PolyForm-Noncommercial-1.0.0. Weight license: `no_weights_reference_baseline`.
- Dataset provenance: none; the baseline is not trained.
- Input: RGB uint8 image, arbitrary size; pipeline tiles at 640 with overlap 96 by default.
- Output: probability map in [0, 1], binary mask at threshold, candidate regions, image-space pixel measurements only.
- Confidence interpretation: raw heuristic score, not a calibrated probability.
- Evaluation: synthetic fixture only (`tests/fixtures/fixture_report.json`); validates geometry and pipeline behavior, not real-world accuracy.
- Runtime: measured synthetic CPU stage latency in `docs/performance.md`; single-image pipeline p50/p95 listed there.
- Known failures: low-contrast surfaces, shadows, joints, glare, materials with dark textures, out-of-distribution imagery.
- Provenance status: `approved_reference_only`; visual screening aid only, human review required.

## RF-DETR context detector candidate

- Intended task: contextual detection of fixed infrastructure components and broad inspection regions.
- Non-goals: crack localization accuracy, thin-defect recall, moving-person/vehicle tracking, identity, pursuit, interception.
- Architecture: RF-DETR small/medium/large candidate through `skerry6.models.rfdetradapter.RFDetrAdapter`.
- Source repository: https://github.com/roboflow/rf-detr
- Checkpoint digest: not present; weights are not shipped and must be declared in a model manifest with SHA-256.
- Code license: Apache-2.0. Weight license: Apache-2.0 for Nano, Small, Medium, Large, and RF-DETR-Seg variants per upstream documentation; some optional/NAS variants use a separate Roboflow Platform Model License and are marked conditional.
- Dataset provenance: COCO pre-training only; infrastructure fine-tuning dataset and manifest are not included.
- Input: RGB, letterboxed to 640x640, ImageNet mean/std normalization.
- Output: bounding boxes with raw scores, class map from COCO; not calibrated for defect classes.
- Confidence interpretation: raw detection score; calibrated score requires a separate held-out calibration artifact.
- Evaluation: none locally; rfdetr package and weights were not installed. Published COCO AP is not evidence of crack or infrastructure defect performance.
- Runtime: not measured locally; requires optional `detection` extra, PyTorch, and model weights.
- Known failures: domain shift to concrete surfaces, thin cracks, occlusion, and unvalidated license variants.
- Provenance status: `experimental`; use only Apache-2.0 variants after manifest verification.

## Anomaly reference baseline

- Intended task: experimental unsupervised-style visual anomaly screening on fixed surfaces.
- Non-goals: calibrated defect probability, defect classification, engineering diagnosis.
- Architecture: local mean/standard-deviation deviation score map (`ReferenceAnomalyBaseline`).
- Checkpoint digest: none; no weights.
- Code license: PolyForm-Noncommercial-1.0.0. Weight license: none (reference code).
- Output: uncalibrated score map; threshold provenance required when used through `AnomalibAdapter`.
- Evaluation: synthetic/unit tests only.
- Limitations: scores are not defect probabilities; thresholds require per-material/per-camera validation.
- Provenance status: `approved_reference_only`, experimental.

## Anomalib / EfficientAD, PatchCore, FastFlow, PaDiM candidate

- Intended task: optional experimental anomaly localization framework, with EfficientAD as a speed baseline and PatchCore/FastFlow/PaDiM as comparison methods.
- Non-goals: default required dependency, validated inference without an injected scorer, production anomaly probability claims.
- Package: anomalib 2.9.0 candidate; method metadata is in `skerry6.models.anomalyadapter`.
- Checkpoint digest: not present.
- Licenses: code and every imported weight must be verified for the exact release before use; metadata marks status as `verify_exact_release`.
- Evaluation: not run locally; anomalib was not installed. MVTec AD and MVTec AD 2 are research references only and require license review before commercial use.
- Limitations: `AnomalibAdapter` fails closed unless an injected scorer produces a valid [0, 1] score map and threshold provenance is declared.
- Provenance status: `experimental`.

## SAM 2 annotation assistance candidate

- Intended task: optional offline mask assistance for human-reviewed annotation.
- Non-goals: hot inference path, automatic labeling without review.
- Source repository: https://github.com/facebookresearch/sam2
- Checkpoint digest: not present.
- License: Apache-2.0 for checkpoints, demo code, and training code per upstream documentation; verify before use.
- Status: not implemented in this release; annotation workflow remains outside the runtime path.

## DINOv3 exclusion note

DINOv3 is excluded from the default commercial model set. Its upstream materials use a separate license agreement, not Apache-2.0. Legal review is required before any use or redistribution.

## Dataset note

No dataset images are shipped. MVTec AD is listed with non-commercial Creative Commons terms; do not place its images in a commercial training corpus without permission or a commercial license. Prefer small internally captured, permissioned datasets with an annotation protocol and grouped splits by asset, session, camera, and time.
