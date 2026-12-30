from __future__ import annotations

from typing import Any

import numpy as np

from skerry6.evaluation.segmentationmetrics import boundary_f1


def registration_quality_metrics(
    registration: dict[str, Any] | None,
    *,
    min_confidence: float = 0.5,
    max_residual: float = 18.0,
    min_overlap_fraction: float = 0.5,
) -> dict[str, Any]:
    if registration is None:
        return {
            "usable": False,
            "registration_status": "missing",
            "reason_codes": ["registration_missing"],
            "confidence": None,
            "residual_mean_abs": None,
            "overlap_fraction": 0.0,
        }
    status = registration.get("status")
    confidence = registration.get("confidence")
    residual = registration.get("residual_mean_abs")
    overlap = float(registration.get("overlap_fraction", 0.0) or 0.0)
    reasons: list[str] = []
    if status != "registered":
        reasons.append(f"registration_status_{status}")
    if confidence is None or float(confidence) < min_confidence:
        reasons.append("confidence_below_threshold")
    if residual is None or float(residual) > max_residual:
        reasons.append("residual_above_threshold")
    if overlap < min_overlap_fraction:
        reasons.append("overlap_below_threshold")
    return {
        "usable": not reasons,
        "registration_status": status,
        "reason_codes": sorted(reasons),
        "confidence": confidence,
        "residual_mean_abs": residual,
        "overlap_fraction": overlap,
        "thresholds": {
            "min_confidence": min_confidence,
            "max_residual": max_residual,
            "min_overlap_fraction": min_overlap_fraction,
        },
    }


def repeat_survey_change_metrics(
    earlier_mask: np.ndarray,
    later_mask: np.ndarray,
    *,
    tolerance: int = 1,
) -> dict[str, Any]:
    earlier = np.asarray(earlier_mask, dtype=bool)
    later = np.asarray(later_mask, dtype=bool)
    if earlier.ndim != 2 or later.ndim != 2 or earlier.shape != later.shape:
        raise ValueError("change masks must be two-dimensional with equal shape")
    earlier_area = int(np.count_nonzero(earlier))
    later_area = int(np.count_nonzero(later))
    intersection = int(np.count_nonzero(earlier & later))
    union = int(np.count_nonzero(earlier | later))
    iou = float(intersection / union) if union else 1.0
    symmetric_difference = int(np.count_nonzero(earlier ^ later))
    area_delta_fraction = float((later_area - earlier_area) / earlier_area) if earlier_area else (1.0 if later_area else 0.0)
    return {
        "metric": "repeat_survey_change_v1",
        "mask_iou": round(iou, 6),
        "mask_symmetric_difference_pixels": symmetric_difference,
        "boundary_f1": round(boundary_f1(later, earlier, tolerance), 6),
        "earlier_area_pixels": earlier_area,
        "later_area_pixels": later_area,
        "area_delta_fraction": round(area_delta_fraction, 6),
        "interpretation": "observed_visual_change_only",
    }
