from __future__ import annotations

from typing import Any

import numpy as np

from skerry6.utils.errors import InputValidationError


def polyline_length_pixels(points: list[tuple[float, float]]) -> float:
    if len(points) < 2:
        return 0.0
    arr = np.asarray(points, dtype=np.float64)
    if not np.all(np.isfinite(arr)):
        raise InputValidationError("polyline points must be finite", stage="measurements")
    deltas = np.diff(arr, axis=0)
    return float(np.sum(np.sqrt(np.sum(deltas * deltas, axis=1))))


def mask_measurements(mask: np.ndarray, *, stats: list[tuple[int, int, int, int, int, int]] | None = None) -> dict[str, Any]:
    binary = np.asarray(mask, dtype=bool)
    if binary.ndim != 2:
        raise InputValidationError("mask must be two-dimensional", stage="measurements")
    height, width = binary.shape
    if stats is not None:
        area = int(sum(entry[5] for entry in stats))
        if area > 0:
            x_min = min(int(entry[1]) for entry in stats)
            y_min = min(int(entry[2]) for entry in stats)
            x_max = max(int(entry[3]) for entry in stats)
            y_max = max(int(entry[4]) for entry in stats)
        else:
            x_min = y_min = x_max = y_max = 0
    else:
        area = int(np.count_nonzero(binary))
        if area > 0:
            ys, xs = np.nonzero(binary)
            x_min, x_max = int(xs.min()), int(xs.max()) + 1
            y_min, y_max = int(ys.min()), int(ys.max()) + 1
        else:
            x_min = y_min = x_max = y_max = 0
    if area == 0:
        return {
            "available": True,
            "area_pixels": 0,
            "bbox_xyxy": None,
            "equivalent_width_pixels": 0.0,
            "extent_ratio": 0.0,
            "measurement_basis": "image_space_pixels",
            "metric_measurement": None,
        }
    bbox = (x_min, y_min, x_max, y_max)
    bbox_w = bbox[2] - bbox[0]
    bbox_h = bbox[3] - bbox[1]
    elongated = max(bbox_w, bbox_h)
    equivalent_width = float(area / elongated) if elongated > 0 else 0.0
    return {
        "available": True,
        "area_pixels": area,
        "bbox_xyxy": [bbox[0], bbox[1], bbox[2], bbox[3]],
        "equivalent_width_pixels": round(equivalent_width, 4),
        "extent_ratio": round(area / float(bbox_w * bbox_h), 6),
        "image_fraction": round(area / float(width * height), 8),
        "measurement_basis": "image_space_pixels",
        "metric_measurement": None,
    }


def metric_from_pixels(pixel_value: float, pixels_per_unit: float | None, unit: str, provenance: str | None) -> dict[str, Any]:
    if pixel_value < 0:
        raise InputValidationError("pixel value must be non-negative", stage="measurements")
    if pixels_per_unit is None or pixels_per_unit <= 0 or not provenance:
        return {
            "status": "unavailable",
            "reason_code": "no_metric_scale_basis",
            "value": None,
            "unit": unit,
            "method": "requires calibrated scale with documented provenance",
        }
    return {
        "status": "estimated",
        "value": round(float(pixel_value / pixels_per_unit), 3),
        "unit": unit,
        "method": "linear_scale_conversion",
        "scale_provenance": provenance,
        "uncertainty": "scale_dependent_not_survey_grade",
    }


def distance_pixels(a: tuple[float, float], b: tuple[float, float]) -> float:
    return float(np.hypot(b[0] - a[0], b[1] - a[1]))
