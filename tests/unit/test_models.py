from __future__ import annotations

import json
from pathlib import Path

import pytest

from skerry6.evidence.hashing import sha256_bytes
from skerry6.models.export import (
    export_contract,
    export_tensorrt_contract,
    onnxruntime_available,
    parity_report,
)
from skerry6.models.manifests import (
    ModelManifest,
    assert_commercial_eligible,
    validate_manifest_payload,
)
from skerry6.models.registry import ModelRegistry
from skerry6.models.rfdetradapter import RFDetrAdapter, package_available, variant_license
from skerry6.models.unetbaseline import (
    ClassicalSurfaceBaseline,
    build_compact_unet,
    dice_loss,
    model_summary,
)
from skerry6.utils.errors import LicenseError, ModelError


def manifest_payload(**overrides):
    payload = {
        "model_id": "rfdetr-small-coco",
        "model_version": "1.0.0",
        "architecture_family": "rf-detr",
        "weight_source_url": "https://example.invalid/rfdetr-small.pth",
        "weight_retrieved_at": "2026-12-29",
        "weight_sha256": "a" * 64,
        "code_license": "Apache-2.0",
        "weight_license": "Apache-2.0",
        "commercial_status": "approved",
        "input_height": 640,
        "input_width": 640,
        "label_map": {"0": "person"},
        "calibration_status": "calibrated",
    }
    payload.update(overrides)
    return payload


def test_manifest_validation_and_commercial_eligibility():
    report = validate_manifest_payload(manifest_payload())
    assert report["schema_valid"] is True
    assert report["commercial_eligible"] is True
    assert report["issues"] == []


def test_manifest_rejects_yolo_family():
    with pytest.raises(LicenseError):
        validate_manifest_payload(manifest_payload(architecture_family="YOLOv8"))
    with pytest.raises(LicenseError):
        validate_manifest_payload(manifest_payload(architecture_family="ultralytics-yolo11"))


def test_manifest_rejects_bad_digest():
    with pytest.raises(LicenseError):
        validate_manifest_payload(manifest_payload(weight_sha256="not-a-digest"))


def test_manifest_flags_unapproved_license():
    report = validate_manifest_payload(manifest_payload(weight_license="Roboflow-Platform-Model-License", commercial_status="conditional"))
    assert report["commercial_eligible"] is False
    assert "commercial_status_not_approved" in report["issues"]
    with pytest.raises(LicenseError):
        assert_commercial_eligible(ModelManifest.model_validate(manifest_payload(weight_license="CC-BY-NC-4.0", commercial_status="approved")))


def test_manifest_rejects_extra_fields():
    with pytest.raises(LicenseError):
        validate_manifest_payload(manifest_payload(unknown_field="x"))


def test_registry_register_list_get(tmp_path: Path):
    registry = ModelRegistry(tmp_path / "cache")
    manifest = ModelManifest.model_validate(manifest_payload())
    registry.register(manifest)
    listed = registry.list_models()
    assert len(listed) == 1
    assert listed[0]["model_id"] == "rfdetr-small-coco"
    assert listed[0]["weight_present"] is False
    loaded = registry.get("rfdetr-small-coco")
    assert loaded.weight_license == "Apache-2.0"
    with pytest.raises(ModelError):
        registry.get("absent-model")


def test_registry_verify_digest(tmp_path: Path):
    registry = ModelRegistry(tmp_path / "cache")
    weights = b"synthetic-weight-bytes"
    weight_path = registry.weight_path("rfdetr-small-coco")
    weight_path.parent.mkdir(parents=True, exist_ok=True)
    weight_path.write_bytes(weights)
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(json.dumps(manifest_payload(weight_sha256=sha256_bytes(weights))), encoding="utf-8")
    report = registry.verify(manifest_path)
    assert report["digest_match"] is True
    manifest_path.write_text(json.dumps(manifest_payload(weight_sha256="b" * 64)), encoding="utf-8")
    with pytest.raises(ModelError):
        registry.verify(manifest_path)


def test_registry_verify_missing_weight(tmp_path: Path):
    registry = ModelRegistry(tmp_path / "cache")
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(json.dumps(manifest_payload()), encoding="utf-8")
    with pytest.raises(ModelError):
        registry.verify(manifest_path)


def test_rfdetr_license_table():
    assert variant_license("nano")["weight_license"] == "Apache-2.0"
    assert variant_license("small")["commercial_status"] == "approved"
    assert variant_license("seg-small")["commercial_status"] == "approved"
    assert variant_license("xl")["commercial_status"] == "conditional"
    assert variant_license("mystery")["commercial_status"] == "unknown"


def test_rfdetr_requires_verified_variant_and_package():
    with pytest.raises(ModelError):
        RFDetrAdapter(variant="xl")
    if not package_available():
        with pytest.raises(ModelError):
            RFDetrAdapter(variant="small")


def test_classical_baseline_detects_dark_line(crack_image, smooth_image):
    baseline = ClassicalSurfaceBaseline()
    probability = baseline.probability_map(crack_image)
    assert probability.shape == (480, 640)
    assert float(probability.min()) >= 0.0 and float(probability.max()) <= 1.0
    mask = baseline.predict(crack_image)
    assert mask.area_pixels() > 100
    smooth_probability = baseline.probability_map(smooth_image)
    assert float(smooth_probability.max()) == 0.0
    with pytest.raises(ModelError):
        ClassicalSurfaceBaseline(window=4)


def test_compact_unet_requires_torch_or_reports_shape():
    summary = model_summary()
    if summary["available"]:
        assert summary["parameters"] > 0
    else:
        assert summary["reason"] == "torch_not_installed"
        with pytest.raises(ModelError):
            build_compact_unet()
        with pytest.raises(ModelError):
            dice_loss(None, None)


def test_export_contracts():
    contract = export_contract("rfdetr-small", "a" * 64, opset=17)
    assert contract["parity_required"] is True
    with pytest.raises(ModelError):
        export_contract("rfdetr-small", "short")
    with pytest.raises(ModelError):
        export_contract("rfdetr-small", "a" * 64, opset=5)
    tensorrt = export_tensorrt_contract("sm_89", "12.4", "10.5", "rfdetr-small", "a" * 64)
    assert tensorrt["portable_across_devices"] is False
    with pytest.raises(ModelError):
        export_tensorrt_contract("", "12.4", "10.5", "m", "a" * 64)


def test_parity_report():
    assert parity_report({"boxes": [1.0], "score": 0.5}, {"boxes": [1.0], "score": 0.5005})["passed"] is True
    assert parity_report({"boxes": [1.0]}, {"boxes": [2.0]})["passed"] is False
    assert parity_report({"a": 1}, {"b": 1})["passed"] is False
    assert isinstance(onnxruntime_available(), bool)
