from __future__ import annotations

import numpy as np
import pytest
from tests.conftest import make_calibration_payload

from skerry6.camera.calibration import CameraCalibration
from skerry6.camera.geometry import (
    ReferencePlane,
    intersect_ray_plane,
    pixel_to_camera_ray,
    pixel_to_world_on_plane,
    plane_footprint,
    project_camera_to_pixel,
)
from skerry6.camera.pose import RigidTransform
from skerry6.utils.errors import CalibrationError, TransformError


@pytest.fixture()
def calibration() -> CameraCalibration:
    return CameraCalibration.model_validate(make_calibration_payload(distortion_model="none", distortion_coefficients=[]))


def test_identity_transform():
    identity = RigidTransform.identity()
    points = np.array([[1.0, 2.0, 3.0]])
    assert np.allclose(identity.apply(points), points)
    assert identity.is_close(identity.inverse())


def test_compose_and_inverse():
    a = RigidTransform.from_euler(10.0, 5.0, 30.0, (1.0, 2.0, 3.0))
    b = RigidTransform.from_euler(-5.0, 15.0, -10.0, (0.5, -1.0, 2.0))
    points = np.array([[0.2, 0.4, 8.0], [-1.0, 0.5, 6.0]])
    forward = a.compose(b).apply(points)
    recovered = b.inverse().compose(a.inverse()).apply(forward)
    assert np.allclose(recovered, points, atol=1e-9)


def test_rotation_matrix_validation():
    with pytest.raises(TransformError):
        RigidTransform.from_arrays(np.array([[2.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]), np.zeros(3))
    with pytest.raises(TransformError):
        RigidTransform.from_arrays(np.diag([1.0, 1.0, -1.0]), np.zeros(3))
    with pytest.raises(TransformError):
        RigidTransform.from_arrays(np.eye(3), np.array([1.0, np.nan, 0.0]))


def test_euler_rotation_axes():
    yaw = RigidTransform.from_euler(0.0, 0.0, 90.0)
    rotated = yaw.apply(np.array([[1.0, 0.0, 0.0]]))
    assert np.allclose(rotated, [[0.0, 1.0, 0.0]], atol=1e-12)
    with pytest.raises(TransformError):
        RigidTransform.from_euler(0.0, 0.0, 0.0, order="xyz")


def test_projection_and_backprojection_roundtrip(calibration):
    points = np.array([[0.0, 0.0, 5.0], [0.5, -0.3, 4.0], [-1.0, 0.8, 6.0]])
    pixels = project_camera_to_pixel(points, calibration, apply_distortion=False)
    rays = pixel_to_camera_ray(pixels, calibration, undistort=False)
    scaled = rays * points[:, 2:3] / rays[:, 2:3]
    assert np.allclose(scaled, points, atol=1e-9)


def test_projection_rejects_points_behind_camera(calibration):
    with pytest.raises(TransformError):
        project_camera_to_pixel(np.array([[0.0, 0.0, -1.0]]), calibration)


def test_pixel_ray_center_is_forward(calibration):
    ray = pixel_to_camera_ray(np.array([[320.0, 240.0]]), calibration, undistort=False)[0]
    assert np.allclose(ray, [0.0, 0.0, 1.0])


def test_ray_plane_intersection():
    plane = ReferencePlane(origin=(0.0, 0.0, 10.0), normal=(0.0, 0.0, -1.0))
    origin = np.array([0.0, 0.0, 0.0])
    directions = np.array([[0.0, 0.0, 1.0], [0.5, 0.0, 1.0]])
    points = intersect_ray_plane(origin, directions, plane)
    assert np.allclose(points[0], [0.0, 0.0, 10.0])
    assert np.allclose(points[1], [5.0, 0.0, 10.0])


def test_ray_parallel_to_plane_is_rejected():
    plane = ReferencePlane(origin=(0.0, 0.0, 10.0), normal=(0.0, 0.0, 1.0))
    with pytest.raises(TransformError):
        intersect_ray_plane(np.zeros(3), np.array([[1.0, 0.0, 0.0]]), plane)


def test_pixel_to_world_on_plane(calibration):
    camera_to_world = RigidTransform.from_euler(0.0, 180.0, 0.0, (0.0, 0.0, 5.0))
    plane = ReferencePlane(origin=(0.0, 0.0, 0.0), normal=(0.0, 0.0, 1.0))
    world = pixel_to_world_on_plane(np.array([[320.0, 240.0]]), calibration, camera_to_world, plane)
    assert world.shape == (1, 3)
    assert np.allclose(world[0], [0.0, 0.0, 0.0], atol=1e-6)


def test_pixel_to_world_requires_validated_calibration(calibration):
    provisional = calibration.model_copy(update={"status": "provisional"})
    with pytest.raises(CalibrationError):
        pixel_to_world_on_plane(np.array([[320.0, 240.0]]), provisional, RigidTransform.identity(), ReferencePlane((0, 0, 5), (0, 0, -1)))


def test_plane_footprint_has_four_corners(calibration):
    camera_to_world = RigidTransform.from_euler(0.0, 180.0, 0.0, (0.0, 0.0, 8.0))
    plane = ReferencePlane(origin=(0.0, 0.0, 0.0), normal=(0.0, 0.0, 1.0))
    footprint = plane_footprint(calibration, camera_to_world, plane)
    assert len(footprint) == 4
    assert all(len(corner) == 3 for corner in footprint)
