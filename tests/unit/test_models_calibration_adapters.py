from __future__ import annotations

import numpy as np
import pytest

from skerry6.evidence.records import DefectFinding
from skerry6.evidence.validation import validate_model_provenance
from skerry6.models.anomalyadapter import AnomalibAdapter, ReferenceAnomalyBaseline, method_metadata
from skerry6.models.calibration import (
    apply_score_calibration,
    fit_score_calibration,
    validate_calibration_artifact,
)
from skerry6.models.defectsegmenter import (
    DefectSegmenter,
    normalize_binary_mask,
    severity_screening,
)
from skerry6.models.modelprofile import list_profiles, select_profile
from skerry6.models.provenance import build_model_provenance
from skerry6.models.taxonomy import (
    DEFECT_TAXONOMY_VERSION,
    TAXONOMY,
    TAXONOMY_LABELS,
    normalize_label,
    taxonomy_document,
    validate_label,
)
from skerry6.utils.errors import InputValidationError, ModelError


def test_taxonomy_contract_and_unknown_labels():
    assert DEFECT_TAXONOMY_VERSION == "1.0.0"
    assert len(TAXONOMY_LABELS) == 14
    assert "crack_visible" in TAXONOMY
    assert taxonomy_document()["labels"][0]["visual_only"] is True
    assert TAXONOMY["crack_visible"]["family"] == "crack"
    assert normalize_label(" Crack Visible ") == "crack_visible"
    assert validate_label("crack-visible") == "crack_visible"
    assert validate_label("not_a_class", strict=False) == "unknown_surface_anomaly"
    with pytest.raises(InputValidationError):
        validate_label("not_a_class")
    document = taxonomy_document()
    assert document["visual_only"] is True
    assert len(document["labels"]) == 14
    assert all("exclusion" in entry for entry in document["labels"])


def test_score_calibration_requires_enough_samples_and_one_class():
    insufficient = fit_score_calibration([0.2, 0.4, 0.8], [0, 0, 1], min_samples=10)
    assert insufficient.status == "insufficient_samples"
    assert "insufficient_calibration_samples" in insufficient.warnings
    assert apply_score_calibration(insufficient, 0.3) == 0.3
    single = fit_score_calibration([0.1] * 60, [0] * 60, min_samples=50)
    assert single.status == "insufficient_samples"
    assert "single_class_calibration_data" in single.warnings
    report = validate_calibration_artifact(insufficient.model_dump())
    assert report["valid"] is True
    assert report["calibrated"] is False
    with pytest.raises(InputValidationError):
        fit_score_calibration([1.2], [1])


def test_score_calibration_fits_separable_scores():
    rng = np.random.default_rng(4)
    labels = np.array([0] * 60 + [1] * 60)
    scores = np.concatenate([rng.normal(0.25, 0.1, 60), rng.normal(0.75, 0.1, 60)])
    scores = np.clip(scores, 0.0, 1.0)
    model = fit_score_calibration(scores.tolist(), labels.tolist(), min_samples=50)
    assert model.status == "calibrated"
    assert model.method == "platt"
    assert model.ece is not None and model.ece < 0.2
    assert model.brier is not None and model.brier < 0.25
    low = apply_score_calibration(model, 0.2)
    high = apply_score_calibration(model, 0.8)
    assert 0.0 <= low < high <= 1.0
    report = validate_calibration_artifact(model.model_dump())
    assert report["calibrated"] is True
    with pytest.raises(ModelError):
        validate_calibration_artifact({"status": "wrong"})


def test_reference_anomaly_baseline_and_anomalib_adapter_contract():
    image = np.full((64, 64, 3), 180, dtype=np.uint8)
    image[20:40, 30:33] = 40
    baseline = ReferenceAnomalyBaseline()
    scores = baseline.score_map(image)
    assert scores.shape == (64, 64)
    assert float(scores.min()) >= 0.0 and float(scores.max()) <= 1.0
    mask = baseline.predict(image, threshold=0.5)
    assert mask.label == "unknown_surface_anomaly"
    provenance = baseline.provenance()
    assert provenance["calibrated_probability"] is False
    assert method_metadata("efficientad")["experimental"] is True
    with pytest.raises(ModelError):
        method_metadata("unknown_method")
    adapter = AnomalibAdapter(method="efficientad", threshold=0.5)
    with pytest.raises(ModelError):
        adapter.score_map(image)
    with pytest.raises(ModelError):
        AnomalibAdapter(method="patchcore", scorer=lambda x: np.zeros(x.shape[:2], dtype=np.float32), threshold_provenance=None).predict(image)
    scored = AnomalibAdapter(
        method="patchcore",
        scorer=lambda x: np.clip(np.mean(x, axis=2) / 255.0, 0.0, 1.0).astype(np.float32),
        threshold=0.5,
        threshold_provenance="validation_split_v1",
    )
    result = scored.predict(image)
    assert result.probability.shape == (64, 64)
    assert scored.provenance()["threshold_provenance"] == "validation_split_v1"
    with pytest.raises(ModelError):
        AnomalibAdapter(method="padim", scorer=lambda x: np.full((10, 10), 0.5), threshold_provenance="x").score_map(image)


def test_defect_segmenter_findings_and_mask_normalization(crack_image: np.ndarray):
    segmenter = DefectSegmenter(label="crack_visible", threshold=0.5)
    mask = segmenter.predict(crack_image)
    assert mask.label == "crack_visible"
    assert mask.area_pixels() > 0
    findings = segmenter.findings(crack_image, asset_id="asset-1", source_image="crack.png", source_sha256="a" * 64)
    assert findings
    for finding in findings:
        parsed = DefectFinding.model_validate(finding)
        assert parsed.finding_class == "crack_visible"
        assert parsed.visual_only is True
        assert parsed.severity_screening in ("screen_low", "screen_moderate", "screen_high")
    calibrated = segmenter.findings(crack_image, asset_id="asset-1", source_image="crack.png", calibrated_scores=lambda value: min(1.0, value * 0.9))
    assert calibrated[0]["calibrated_score"] is not None
    record = segmenter.record(crack_image)
    assert record["taxonomy_version"] == "1.0.0"
    raw_mask = np.zeros((10, 10), dtype=bool)
    raw_mask[0:2, 0:2] = True
    raw_mask[6:9, 6:9] = True
    cleaned = normalize_binary_mask(raw_mask, min_area_pixels=5)
    assert int(cleaned.sum()) == 9
    assert severity_screening(0.0) == "screen_undetermined"
    with pytest.raises(InputValidationError):
        DefectSegmenter(label="unknown_label")


def test_model_profiles_select_deterministically_without_resolution_downgrade():
    profiles = list_profiles()
    assert any(item["profile_id"] == "reference_surface_cpu" for item in profiles)
    selected = select_profile("surface_segmentation", 640, 480)
    assert selected["status"] == "selected"
    assert selected["selected"]["profile_id"] == "reference_surface_cpu"
    assert selected["policy"] == "deterministic_no_silent_resolution_downgrade"
    unsupported_task = select_profile("moving_entity_tracking", 640, 480)
    assert unsupported_task["status"] == "unsupported"
    assert "task_mismatch" in unsupported_task["reason_codes"]
    tiny = select_profile("surface_segmentation", 100, 100)
    assert tiny["status"] == "unsupported"
    high_defect = select_profile("surface_segmentation", 640, 480, required_min_defect_pixels=50.0)
    assert high_defect["status"] == "unsupported"
    low_memory = select_profile("surface_segmentation", 640, 480, available_memory_mb=64)
    assert low_memory["status"] == "unsupported"
    experimental = select_profile("anomaly_localization", 640, 480, allow_experimental=True)
    assert experimental["status"] == "selected"
    assert experimental["selected"]["profile_id"] == "anomaly_reference_cpu"


def test_model_provenance_builder_and_validation():
    provenance = build_model_provenance(
        architecture="reference_surface_baseline",
        model_version="reference_surface_baseline@1",
        code_license="Apache-2.0",
        weight_license="no_weights_reference_baseline",
        preprocessor_version="surface_baseline_v1",
        commercial_review_status="approved_reference_only",
    )
    report = validate_model_provenance(provenance)
    assert report["valid"] is True
    assert "missing_checkpoint_digest" in report["warnings"]
    assert provenance["taxonomy_version"] == "1.0.0"
    invalid = dict(provenance)
    invalid["checkpoint_sha256"] = "not-a-digest"
    assert "invalid_checkpoint_digest" in validate_model_provenance(invalid)["issues"]
    missing = {"architecture": "x"}
    assert validate_model_provenance(missing)["valid"] is False
    with pytest.raises(ModelError):
        build_model_provenance(architecture="", model_version="1", code_license="Apache-2.0", weight_license="Apache-2.0")
