from __future__ import annotations

import numpy as np

from skerry6.utils.errors import InputValidationError


def ensure_rgb(array: np.ndarray) -> np.ndarray:
    if array.ndim == 2:
        return np.repeat(array[:, :, None], 3, axis=2).astype(np.uint8, copy=False)
    if array.ndim != 3:
        raise InputValidationError("image array must be 2D or 3D", stage="color")
    channels = array.shape[2]
    if channels == 3:
        return array.astype(np.uint8, copy=False)
    if channels == 4:
        return array[:, :, :3].astype(np.uint8, copy=False)
    if channels == 1:
        return np.repeat(array, 3, axis=2).astype(np.uint8, copy=False)
    raise InputValidationError("unsupported channel count", stage="color", details={"channels": channels})


def rgb_to_bgr(array: np.ndarray) -> np.ndarray:
    rgb = ensure_rgb(array)
    return rgb[:, :, ::-1].copy()


def bgr_to_rgb(array: np.ndarray) -> np.ndarray:
    return rgb_to_bgr(array)


def to_float01(array: np.ndarray) -> np.ndarray:
    if array.dtype == np.uint8:
        return array.astype(np.float32) / 255.0
    if array.dtype in (np.float32, np.float64):
        return np.clip(array.astype(np.float32), 0.0, 1.0)
    return np.clip(array.astype(np.float32) / 255.0, 0.0, 1.0)


def to_uint8(array: np.ndarray) -> np.ndarray:
    if array.dtype == np.uint8:
        return array
    value = array.astype(np.float32)
    if value.size and float(np.max(value)) <= 1.0 and float(np.min(value)) >= 0.0:
        value = value * 255.0
    result: np.ndarray = np.clip(np.rint(value), 0, 255).astype(np.uint8)
    return result


def normalize_rgb(array: np.ndarray, mean: tuple[float, float, float], std: tuple[float, float, float]) -> np.ndarray:
    rgb = to_float01(array)
    mean_array = np.asarray(mean, dtype=np.float32).reshape(1, 1, 3)
    std_array = np.asarray(std, dtype=np.float32).reshape(1, 1, 3)
    if np.any(std_array <= 0):
        raise InputValidationError("normalization std must be positive", stage="color")
    result: np.ndarray = (rgb - mean_array) / std_array
    return result
