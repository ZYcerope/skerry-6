from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

from skerry6.config.settings import InspectionConfig, QualityThresholds
from skerry6.evidence.hashing import sha256_file
from skerry6.pipeline.runner import inspect_image
from skerry6.processing.framequality import assess_frame_quality
from skerry6.utils.errors import SkerryError
from skerry6.vision.postprocess import iou


def test_fixed_synthetic_crack_box_regression(crack_png: Path):
    bundle = inspect_image(crack_png, InspectionConfig(task="object_detection")).bundle
    best = max(bundle["detections"], key=lambda d: d["confidence"])
    expected = (318.0, 60.0, 321.0, 420.0)
    assert iou(tuple(best["box"]), expected) > 0.9
    assert bundle["asset"]["sha256"] == sha256_file(crack_png)


def test_corrupt_and_truncated_files_fail_without_partial_bundle(tmp_path: Path):
    good = tmp_path / "good.png"
    Image.fromarray(np.full((32, 32, 3), 120, dtype=np.uint8)).save(good)
    data = good.read_bytes()
    truncated = tmp_path / "truncated.png"
    truncated.write_bytes(data[:20])
    output = tmp_path / "evidence.json"
    try:
        inspect_image(truncated, output_path=output)
        raised = False
    except SkerryError:
        raised = True
    assert raised is True
    assert not output.exists()


def test_missing_exif_and_partial_metadata_are_safe(smooth_image, tmp_path: Path):
    path = tmp_path / "noexif.jpg"
    Image.fromarray(smooth_image, mode="RGB").save(path)
    bundle = inspect_image(path, InspectionConfig(task="quality_only")).bundle
    assert bundle["asset"]["exif_orientation"] == 1
    assert bundle["asset"]["orientation_applied"] is False
    assert bundle["asset"]["gps"] == {}


def test_low_light_and_flat_low_contrast_warnings():
    low_light = np.full((480, 640, 3), 25, dtype=np.uint8)
    low_light[100:380, 300:310] = 30
    report = assess_frame_quality(low_light)
    assert "underexposed" in report["warnings"]
    flat = np.full((480, 640, 3), 150, dtype=np.uint8)
    flat[:, :, 0] = 151
    assert "low_contrast" in assess_frame_quality(flat, QualityThresholds(contrast_min_std=20.0))["warnings"]


def test_joint_and_shadow_like_negative_pattern_is_candidate_not_confirmed(crack_png: Path):
    bundle = inspect_image(crack_png, InspectionConfig()).bundle
    regions = bundle["anomalies"]["regions"]
    assert all(region["claim_scope"] == "visual_indicator_only" for region in regions)
    assert all(region["human_review_status"] == "pending_review" for region in regions)
    assert any("candidate" in region["label"] for region in regions)


def test_no_metric_measurement_without_scale(crack_png: Path):
    bundle = inspect_image(crack_png, InspectionConfig()).bundle
    assert bundle["measurements"]["metric_measurement"] is None
    assert bundle["geospatial"]["available"] is False
