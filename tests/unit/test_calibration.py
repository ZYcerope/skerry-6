from __future__ import annotations

import numpy as np
import pytest
from tests.conftest import make_calibration_payload

from skerry6.camera.calibration import (
    CameraCalibration,
    ReprojectionStats,
    validate_calibration_payload,
)
from skerry6.camera.distortion import distort_points, undistort_points
from skerry6.utils.errors import CalibrationError


def test_calibration_payload_validates_metric_eligibility():
    report = validate_calibration_payload(make_calibration_payload())
    assert report["schema_valid"] is True
    assert report["metric_eligible"] is True
    assert report["issues"] == []


def test_calibration_missing_validation_is_flagged():
    report = validate_calibration_payload(make_calibration_payload(held_out_validation=False, calibration_image_count=3))
    assert report["metric_eligible"] is False
    assert "missing_held_out_validation" in report["issues"]
    assert "insufficient_calibration_images" in report["issues"]


def test_bad_intrinsic_matrix_rejected():
    broken = make_calibration_payload(intrinsic_matrix=[[0.0, 0.0, 320.0], [0.0, 500.0, 240.0], [0.0, 0.0, 1.0]])
    with pytest.raises(CalibrationError):
        validate_calibration_payload(broken)
    non_square = make_calibration_payload(intrinsic_matrix=[[500.0, 0.0, 320.0], [0.0, 500.0, 240.0]])
    with pytest.raises(CalibrationError):
        validate_calibration_payload(non_square)
    skew = make_calibration_payload(intrinsic_matrix=[[500.0, 1.0, 320.0], [0.0, 500.0, 240.0], [0.0, 0.0, 1.0]])
    with pytest.raises(CalibrationError):
        validate_calibration_payload(skew)


def test_principal_point_outside_image_rejected():
    with pytest.raises(Exception):
        CameraCalibration.model_validate(make_calibration_payload(intrinsic_matrix=[[500.0, 0.0, 999.0], [0.0, 500.0, 240.0], [0.0, 0.0, 1.0]]))


def test_distortion_free_model_rejects_coefficients():
    with pytest.raises(Exception):
        CameraCalibration.model_validate(make_calibration_payload(distortion_model="none", distortion_coefficients=[0.1, 0.0, 0.0, 0.0]))


def test_reprojection_statistics_order_enforced():
    with pytest.raises(Exception):
        ReprojectionStats(mean=2.0, median=0.5, p95=1.0, maximum=3.0, sample_count=10)
    with pytest.raises(Exception):
        ReprojectionStats(mean=0.1, median=0.2, p95=0.15, maximum=0.5, sample_count=10)


def test_scaled_calibration_scales_intrinsics():
    calibration = CameraCalibration.model_validate(make_calibration_payload())
    half = calibration.scaled_to(320, 240)
    assert half.image_width == 320
    assert half.intrinsic_matrix[0][0] == pytest.approx(250.0)
    assert half.intrinsic_matrix[1][1] == pytest.approx(250.0)
    assert half.intrinsic_matrix[0][2] == pytest.approx(160.0)
    assert half.status == "provisional"
    with pytest.raises(CalibrationError):
        calibration.scaled_to(0, 100)


def test_identity_distortion_is_noop():
    calibration = CameraCalibration.model_validate(make_calibration_payload(distortion_model="none", distortion_coefficients=[]))
    points = np.array([[10.0, 20.0], [320.0, 240.0], [600.0, 100.0]])
    assert np.allclose(distort_points(points, calibration), points)
    assert np.allclose(undistort_points(points, calibration), points)


def test_distort_undistort_roundtrip():
    calibration = CameraCalibration.model_validate(make_calibration_payload())
    points = np.array([[100.0, 120.0], [320.0, 240.0], [540.0, 360.0], [50.0, 430.0]])
    distorted = distort_points(points, calibration)
    assert not np.allclose(distorted, points)
    recovered = undistort_points(distorted, calibration, iterations=50)
    assert np.allclose(recovered, points, atol=1e-6)


def test_fisheye_requires_four_coefficients():
    with pytest.raises(Exception):
        CameraCalibration.model_validate(make_calibration_payload(distortion_model="fisheye", distortion_coefficients=[0.1, 0.0]))
    calibration = CameraCalibration.model_validate(make_calibration_payload(distortion_model="fisheye", distortion_coefficients=[0.01, 0.001, 0.0, 0.0]))
    points = np.array([[100.0, 120.0], [500.0, 300.0]])
    distorted = distort_points(points, calibration)
    assert distorted.shape == points.shape


def test_plumb_bob_accepts_zero_coefficients_list():
    calibration = CameraCalibration.model_validate(make_calibration_payload(distortion_coefficients=[]))
    points = np.array([[10.0, 10.0]])
    assert np.allclose(distort_points(points, calibration), points)
