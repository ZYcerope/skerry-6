from __future__ import annotations

import numpy as np

from skerry6.config.settings import QualityThresholds
from skerry6.processing.framequality import assess_frame_quality


def test_sharp_textured_image_has_no_blur_warning(crack_image):
    report = assess_frame_quality(crack_image)
    assert "likely_blur" not in report["warnings"]
    assert report["signals"]["width"] == 640
    assert report["signals"]["height"] == 480


def test_flat_image_flags_blur_and_contrast(smooth_image):
    report = assess_frame_quality(smooth_image)
    assert "likely_blur" in report["warnings"]
    assert "low_contrast" in report["warnings"]
    assert report["status"] == "flagged"


def test_dark_image_flags_underexposure():
    dark = np.full((400, 400, 3), 3, dtype=np.uint8)
    report = assess_frame_quality(dark)
    assert "underexposed" in report["warnings"]
    assert "shadow_clipping" in report["warnings"]


def test_bright_image_flags_overexposure():
    bright = np.full((400, 400, 3), 253, dtype=np.uint8)
    report = assess_frame_quality(bright)
    assert "overexposed" in report["warnings"]
    assert "highlight_clipping" in report["warnings"]
    assert "glare" in report["warnings"]


def test_low_resolution_blocks_object_detection():
    small = np.zeros((100, 120, 3), dtype=np.uint8)
    small[::2] = 255
    report = assess_frame_quality(small)
    assert "low_resolution" in report["warnings"]
    assert report["task_assessment"]["object_detection"]["recommendation"] == "request_recapture"


def test_task_specific_recommendations_differ():
    blurry = np.full((700, 700, 3), 128, dtype=np.uint8)
    report = assess_frame_quality(blurry)
    assert report["task_assessment"]["surface_segmentation"]["recommendation"] == "request_recapture"


def test_thresholds_are_configurable(crack_image):
    strict = QualityThresholds(blur_min_laplacian_variance=1e9)
    report = assess_frame_quality(crack_image, strict)
    assert "likely_blur" in report["warnings"]
    assert report["thresholds"]["blur_min_laplacian_variance"] == 1e9


def test_report_lists_measured_and_unmeasured_signals(crack_image):
    report = assess_frame_quality(crack_image)
    assert "laplacian_variance" in report["measured_signals"]
    assert "perspective_angle" in report["unmeasured_signals"]
