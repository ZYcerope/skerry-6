from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from skerry6.camera.calibration import CameraCalibration
from skerry6.camera.distortion import distort_points, undistort_points
from skerry6.camera.pose import RigidTransform
from skerry6.utils.errors import CalibrationError, TransformError


@dataclass(frozen=True)
class ReferencePlane:
    origin: tuple[float, float, float]
    normal: tuple[float, float, float]
    units: str = "m"

    def unit_normal(self) -> np.ndarray:
        normal = np.asarray(self.normal, dtype=np.float64)
        norm = float(np.linalg.norm(normal))
        if norm < 1e-12:
            raise TransformError("plane normal must be non-zero", stage="geometry")
        return normal / norm


def pixel_to_camera_ray(points_xy: np.ndarray, calibration: CameraCalibration, undistort: bool = True) -> np.ndarray:
    pts = np.asarray(points_xy, dtype=np.float64).reshape(-1, 2)
    corrected = undistort_points(pts, calibration) if undistort else pts
    k_inv = np.linalg.inv(calibration.k_matrix())
    homogeneous = np.concatenate([corrected, np.ones((corrected.shape[0], 1))], axis=1)
    rays = homogeneous @ k_inv.T
    norms = np.linalg.norm(rays, axis=1, keepdims=True)
    result: np.ndarray = rays / norms
    return result


def project_camera_to_pixel(points_xyz: np.ndarray, calibration: CameraCalibration, apply_distortion: bool = True) -> np.ndarray:
    pts = np.asarray(points_xyz, dtype=np.float64).reshape(-1, 3)
    if np.any(pts[:, 2] <= 1e-9):
        raise TransformError("camera points must lie in front of the camera (z > 0)", stage="geometry")
    k = calibration.k_matrix()
    homogeneous = pts @ k.T
    pixels = homogeneous[:, :2] / homogeneous[:, 2:3]
    if apply_distortion and calibration.distortion_model != "none" and calibration.distortion_coefficients:
        pixels = distort_points(pixels, calibration)
    result: np.ndarray = np.asarray(pixels, dtype=np.float64)
    return result


def intersect_ray_plane(origin: np.ndarray, directions: np.ndarray, plane: ReferencePlane) -> np.ndarray:
    origin_arr = np.asarray(origin, dtype=np.float64).reshape(3)
    dirs = np.asarray(directions, dtype=np.float64).reshape(-1, 3)
    normal = plane.unit_normal()
    plane_origin = np.asarray(plane.origin, dtype=np.float64).reshape(3)
    denominator = dirs @ normal
    if np.any(np.abs(denominator) < 1e-9):
        raise TransformError("ray is parallel to the reference plane", stage="geometry")
    t = float(np.dot(plane_origin - origin_arr, normal)) / denominator
    if np.any(t <= 0):
        raise TransformError("ray does not intersect the plane in front of the camera", stage="geometry")
    result: np.ndarray = origin_arr + dirs * t[:, None]
    return result


def pixel_to_world_on_plane(
    points_xy: np.ndarray,
    calibration: CameraCalibration,
    camera_to_world: RigidTransform,
    plane: ReferencePlane,
) -> np.ndarray:
    if calibration.status != "validated" or not calibration.held_out_validation:
        raise CalibrationError("calibration must be validated with held-out evidence", stage="geometry")
    rays_camera = pixel_to_camera_ray(points_xy, calibration, undistort=True)
    world_origin = camera_to_world.apply(np.zeros((1, 3)))[0]
    world_dirs = camera_to_world.apply(rays_camera) - world_origin
    return intersect_ray_plane(world_origin, world_dirs, plane)


def plane_footprint(calibration: CameraCalibration, camera_to_world: RigidTransform, plane: ReferencePlane) -> list[list[float]]:
    width = calibration.image_width
    height = calibration.image_height
    corners = np.array(
        [[0.0, 0.0], [width, 0.0], [width, height], [0.0, height]],
        dtype=np.float64,
    )
    world = pixel_to_world_on_plane(corners, calibration, camera_to_world, plane)
    return [[round(float(x), 3), round(float(y), 3), round(float(z), 3)] for x, y, z in world]


def geometry_summary(points: np.ndarray) -> dict[str, Any]:
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    if pts.shape[0] == 0:
        return {"count": 0}
    return {
        "count": int(pts.shape[0]),
        "min": [round(float(v), 3) for v in pts.min(axis=0)],
        "max": [round(float(v), 3) for v in pts.max(axis=0)],
        "mean": [round(float(v), 3) for v in pts.mean(axis=0)],
    }
