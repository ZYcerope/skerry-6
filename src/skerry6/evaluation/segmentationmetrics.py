from __future__ import annotations

from typing import Any

import numpy as np


def _as_binary(mask: np.ndarray) -> np.ndarray:
    array = np.asarray(mask)
    if array.ndim != 2:
        raise ValueError("mask must be two-dimensional")
    return array.astype(bool)


def segmentation_confusion(prediction: np.ndarray, target: np.ndarray) -> dict[str, int]:
    pred = _as_binary(prediction)
    truth = _as_binary(target)
    if pred.shape != truth.shape:
        raise ValueError("prediction and target shapes differ")
    return {
        "tp": int(np.count_nonzero(pred & truth)),
        "fp": int(np.count_nonzero(pred & ~truth)),
        "fn": int(np.count_nonzero(~pred & truth)),
        "tn": int(np.count_nonzero(~pred & ~truth)),
    }


def dice_score(prediction: np.ndarray, target: np.ndarray) -> float:
    c = segmentation_confusion(prediction, target)
    denominator = 2 * c["tp"] + c["fp"] + c["fn"]
    return float(2 * c["tp"] / denominator) if denominator else 1.0


def iou_score(prediction: np.ndarray, target: np.ndarray) -> float:
    c = segmentation_confusion(prediction, target)
    denominator = c["tp"] + c["fp"] + c["fn"]
    return float(c["tp"] / denominator) if denominator else 1.0


def _dilate(mask: np.ndarray, radius: int) -> np.ndarray:
    if radius <= 0:
        return mask.copy()
    padded = np.pad(mask, radius, mode="constant", constant_values=False)
    height, width = mask.shape
    output = np.zeros_like(mask, dtype=bool)
    for dy in range(-radius, radius + 1):
        for dx in range(-radius, radius + 1):
            output |= padded[radius + dy : radius + dy + height, radius + dx : radius + dx + width]
    return output


def boundary_f1(prediction: np.ndarray, target: np.ndarray, tolerance: int = 1) -> float:
    pred = _as_binary(prediction)
    truth = _as_binary(target)
    if pred.shape != truth.shape:
        raise ValueError("prediction and target shapes differ")
    if not pred.any() and not truth.any():
        return 1.0
    if not pred.any() or not truth.any():
        return 0.0
    pred_boundary = pred & ~_erode(pred)
    truth_boundary = truth & ~_erode(truth)
    if not pred_boundary.any() or not truth_boundary.any():
        return 0.0
    pred_match = float(np.count_nonzero(pred_boundary & _dilate(truth_boundary, tolerance)))
    truth_match = float(np.count_nonzero(truth_boundary & _dilate(pred_boundary, tolerance)))
    precision = pred_match / float(np.count_nonzero(pred_boundary))
    recall = truth_match / float(np.count_nonzero(truth_boundary))
    if precision + recall == 0:
        return 0.0
    return float(2 * precision * recall / (precision + recall))


def _erode(mask: np.ndarray) -> np.ndarray:
    padded = np.pad(mask, 1, mode="constant", constant_values=False)
    height, width = mask.shape
    output = np.ones_like(mask, dtype=bool)
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            output &= padded[1 + dy : 1 + dy + height, 1 + dx : 1 + dx + width]
    return output


def evaluate_segmentation(prediction: np.ndarray, target: np.ndarray, tolerance: int = 1) -> dict[str, Any]:
    c = segmentation_confusion(prediction, target)
    precision = c["tp"] / (c["tp"] + c["fp"]) if (c["tp"] + c["fp"]) else 0.0
    recall = c["tp"] / (c["tp"] + c["fn"]) if (c["tp"] + c["fn"]) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    megapixels = float(prediction.size) / 1_000_000.0
    return {
        "metric": "segmentation_summary_v1",
        "confusion": c,
        "dice": round(dice_score(prediction, target), 6),
        "iou": round(iou_score(prediction, target), 6),
        "precision": round(precision, 6),
        "recall": round(recall, 6),
        "f1": round(f1, 6),
        "boundary_f1": round(boundary_f1(prediction, target, tolerance), 6),
        "false_positives_per_megapixel": round(c["fp"] / megapixels, 4) if megapixels > 0 else 0.0,
        "pixel_count": int(prediction.size),
    }
