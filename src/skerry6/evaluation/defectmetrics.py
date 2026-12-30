from __future__ import annotations

from typing import Any

import numpy as np

from skerry6.evaluation.segmentationmetrics import (
    _as_binary,
    _dilate,
    _erode,
    evaluate_segmentation,
)


def _skeleton(mask: np.ndarray) -> np.ndarray:
    current = mask.copy()
    skeleton = np.zeros_like(mask, dtype=bool)
    while current.any():
        eroded = _erode(current)
        opened = _dilate(eroded, 1)
        skeleton |= current & ~opened
        if np.array_equal(eroded, current):
            break
        current = eroded
    return skeleton


def skeleton_continuity(prediction: np.ndarray, target: np.ndarray, tolerance: int = 1) -> float:
    pred = _as_binary(prediction)
    truth = _as_binary(target)
    if pred.shape != truth.shape:
        raise ValueError("prediction and target shapes differ")
    if not pred.any() and not truth.any():
        return 1.0
    if not pred.any() or not truth.any():
        return 0.0
    pred_skeleton = _skeleton(pred)
    truth_skeleton = _skeleton(truth)
    if not pred_skeleton.any() or not truth_skeleton.any():
        return 0.0
    pred_match = float(np.count_nonzero(pred_skeleton & _dilate(truth_skeleton, tolerance)))
    truth_match = float(np.count_nonzero(truth_skeleton & _dilate(pred_skeleton, tolerance)))
    precision = pred_match / float(np.count_nonzero(pred_skeleton))
    recall = truth_match / float(np.count_nonzero(truth_skeleton))
    if precision + recall == 0.0:
        return 0.0
    return float(2.0 * precision * recall / (precision + recall))


def minimum_defect_width_pixels(mask: np.ndarray) -> int:
    binary = _as_binary(mask)
    if not binary.any():
        return 0
    width = 1
    current = binary.copy()
    while True:
        eroded = _erode(current)
        if not eroded.any():
            break
        width += 2
        if np.array_equal(eroded, current):
            break
        current = eroded
    return width


def thin_defect_width_m(mask: np.ndarray, ground_sampling_distance_m: float | None) -> dict[str, Any]:
    pixels = minimum_defect_width_pixels(mask)
    if ground_sampling_distance_m is None or ground_sampling_distance_m <= 0:
        return {
            "status": "unavailable",
            "reason_code": "no_ground_sampling_distance",
            "minimum_width_pixels": pixels,
            "minimum_width_m": None,
        }
    return {
        "status": "estimated",
        "reason_code": None,
        "minimum_width_pixels": pixels,
        "minimum_width_m": round(pixels * ground_sampling_distance_m, 6),
        "ground_sampling_distance_m": ground_sampling_distance_m,
        "method": "iterative_morphological_erosion_full_width",
        "note": "visible mask width only; not crack depth or internal width",
    }


def evaluate_defect_segmentation(
    prediction: np.ndarray,
    target: np.ndarray,
    *,
    background: np.ndarray | None = None,
    boundary_tolerance: int = 1,
    ground_sampling_distance_m: float | None = None,
) -> dict[str, Any]:
    pred = _as_binary(prediction)
    truth = _as_binary(target)
    if pred.shape != truth.shape:
        raise ValueError("prediction and target shapes differ")
    base = evaluate_segmentation(pred, truth, boundary_tolerance)
    false_positive_rate = 0.0
    false_positive_pixels = 0
    background_pixels = 0
    if background is not None:
        bg = _as_binary(background)
        if bg.shape != pred.shape:
            raise ValueError("background mask shape differs from prediction")
        background_pixels = int(np.count_nonzero(bg))
        false_positive_pixels = int(np.count_nonzero(pred & bg))
        false_positive_rate = float(false_positive_pixels / background_pixels) if background_pixels else 0.0
    result = {
        "metric": "defect_segmentation_summary_v1",
        "pixel_precision": base["precision"],
        "pixel_recall": base["recall"],
        "dice": base["dice"],
        "iou": base["iou"],
        "boundary_f1": base["boundary_f1"],
        "skeleton_continuity_f1": round(skeleton_continuity(pred, truth, boundary_tolerance), 6),
        "minimum_detectable_width": thin_defect_width_m(truth, ground_sampling_distance_m),
        "false_positive_rate_on_clean_surface": round(false_positive_rate, 8),
        "false_positive_pixels_on_clean_surface": false_positive_pixels,
        "clean_surface_pixels": background_pixels,
        "confusion": base["confusion"],
        "pixel_count": base["pixel_count"],
        "note": "2d visible mask metrics only; crack depth, load capacity, and internal condition are not measurable from this output",
    }
    return result
