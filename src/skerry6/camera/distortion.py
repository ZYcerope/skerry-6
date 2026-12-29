from __future__ import annotations

import numpy as np

from skerry6.camera.calibration import CameraCalibration


def _normalized(points: np.ndarray, k: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    fx, skew, cx = k[0]
    fy, cy = k[1][1], k[1][2]
    x = (points[:, 0] - cx) / fx
    y = (points[:, 1] - cx * 0.0 - cy) / fy
    if skew != 0.0:
        x = x - skew * y / fx
    return x, y


def distort_points(points_xy: np.ndarray, calibration: CameraCalibration) -> np.ndarray:
    pts = np.asarray(points_xy, dtype=np.float64).reshape(-1, 2)
    k = calibration.k_matrix()
    coeffs = list(calibration.distortion_coefficients)
    x, y = _normalized(pts, k)
    if calibration.distortion_model == "none" or not coeffs:
        return pts.copy()
    if calibration.distortion_model == "fisheye":
        k1, k2, k3, k4 = coeffs
        r = np.sqrt(x * x + y * y)
        theta = np.arctan(r)
        theta_d = theta * (1 + k1 * theta**2 + k2 * theta**4 + k3 * theta**6 + k4 * theta**8)
        scale = np.where(r > 1e-12, theta_d / np.maximum(r, 1e-12), 1.0)
        xd, yd = x * scale, y * scale
    else:
        padded = coeffs + [0.0] * (4 - len(coeffs)) if len(coeffs) < 4 else coeffs
        k1, k2, p1, p2 = padded[0], padded[1], padded[2], padded[3]
        k3 = padded[4] if len(padded) > 4 else 0.0
        r2 = x * x + y * y
        radial = 1 + k1 * r2 + k2 * r2**2 + k3 * r2**3
        xd = x * radial + 2 * p1 * x * y + p2 * (r2 + 2 * x * x)
        yd = y * radial + p1 * (r2 + 2 * y * y) + 2 * p2 * x * y
    fx, skew, cx = k[0]
    fy, cy = k[1][1], k[1][2]
    u = fx * xd + skew * yd + cx
    v = fy * yd + cy
    return np.stack([u, v], axis=1)


def undistort_points(points_xy: np.ndarray, calibration: CameraCalibration, iterations: int = 20, tolerance: float = 1e-10) -> np.ndarray:
    pts = np.asarray(points_xy, dtype=np.float64).reshape(-1, 2)
    if calibration.distortion_model == "none" or not calibration.distortion_coefficients:
        return pts.copy()
    k = calibration.k_matrix()
    fx, skew, cx = k[0]
    fy, cy = k[1][1], k[1][2]
    xd = (pts[:, 0] - cx) / fx
    yd = (pts[:, 1] - cy) / fy
    if calibration.distortion_model == "fisheye":
        x, y = xd.copy(), yd.copy()
    else:
        coeffs = list(calibration.distortion_coefficients) + [0.0] * 5
        k1, k2, p1, p2, k3 = coeffs[:5]
        x, y = xd.copy(), yd.copy()
        for _ in range(iterations):
            r2 = x * x + y * y
            radial = 1 + k1 * r2 + k2 * r2**2 + k3 * r2**3
            delta_x = 2 * p1 * x * y + p2 * (r2 + 2 * x * x)
            delta_y = p1 * (r2 + 2 * y * y) + 2 * p2 * x * y
            x_new = (xd - delta_x) / radial
            y_new = (yd - delta_y) / radial
            if float(np.max(np.abs(x_new - x))) < tolerance and float(np.max(np.abs(y_new - y))) < tolerance:
                x, y = x_new, y_new
                break
            x, y = x_new, y_new
    u = fx * x + skew * y + cx
    v = fy * y + cy
    return np.stack([u, v], axis=1)
