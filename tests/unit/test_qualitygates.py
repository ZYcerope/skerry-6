from __future__ import annotations

import numpy as np
import pytest

from skerry6.processing.quality import assess_image_quality


def test_smooth_image_flags_blur_and_low_contrast():
    image = np.full((240, 320, 3), 200, dtype=np.uint8)
    report = assess_image_quality(image)
    assert "likely_blur" in report["warnings"]
    assert "low_contrast" in report["warnings"]
    assert report["status"] == "flagged"
    assert report["task_assessment"]["surface_segmentation"]["recommendation"] == "request_recapture"
    assert report["signals"]["laplacian_variance"] == 0.0


def test_textured_crack_image_passes_sharpness(crack_image: np.ndarray):
    report = assess_image_quality(crack_image, task="object_detection")
    assert "likely_blur" not in report["warnings"]
    assert report["recommendation"] in ("accept", "accept_with_warning")
    assert report["signals"]["width"] == 640
    assert report["signals"]["height"] == 480


def test_exposure_warnings_dark_and_bright():
    dark = np.zeros((64, 64, 3), dtype=np.uint8)
    dark_report = assess_image_quality(dark)
    assert "underexposed" in dark_report["warnings"]
    assert "shadow_clipping" in dark_report["warnings"]
    bright = np.full((64, 64, 3), 255, dtype=np.uint8)
    bright_report = assess_image_quality(bright)
    assert "overexposed" in bright_report["warnings"]
    assert "highlight_clipping" in bright_report["warnings"]
    assert "glare" in bright_report["warnings"]


def test_resolution_gate_for_thin_defect():
    image = np.full((80, 80, 3), 128, dtype=np.uint8)
    image[10:70:4, :] = 0
    report = assess_image_quality(image, task="surface_segmentation", min_defect_pixels=16)
    assert "low_resolution" in report["warnings"]
    assert "low_resolution_for_thin_surface" in report["warnings"]
    assert "insufficient_resolution_for_target_defect" in report["warnings"]
    assert report["task_assessment"]["surface_segmentation"]["recommendation"] == "request_recapture"


def test_calibration_status_and_trace_are_deterministic():
    rng = np.random.default_rng(3)
    image = rng.integers(0, 255, size=(96, 128, 3), dtype=np.uint8)
    first = assess_image_quality(image, calibration_status="stale", task="quality_only")
    second = assess_image_quality(image, calibration_status="stale", task="quality_only")
    assert first["warnings"] == second["warnings"]
    assert first["processing_trace"] == second["processing_trace"]
    assert "calibration_not_validated" in first["warnings"]
    assert first["task_assessment"]["quality_only"]["recommendation"] in ("accept", "review", "reject")


def test_non_two_dimensional_image_rejected():
    with pytest.raises(ValueError):
        assess_image_quality(np.asarray(5, dtype=np.uint8))
