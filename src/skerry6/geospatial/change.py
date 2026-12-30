from __future__ import annotations

from typing import Any

import numpy as np

from skerry6.geospatial.uncertainty import propagate_metric_uncertainty
from skerry6.utils.errors import InputValidationError
from skerry6.vision.segmentation import connected_components

CHANGE_CLASSES = (
    "new_visual_candidate",
    "previously_observed_candidate",
    "apparent_area_increase",
    "apparent_area_decrease",
    "not_visible_in_followup",
    "comparison_unreliable",
)


def _apply_translation(mask: np.ndarray, dx: int, dy: int) -> np.ndarray:
    height, width = mask.shape
    shifted = np.zeros_like(mask, dtype=bool)
    src_x0 = max(0, -dx)
    src_y0 = max(0, -dy)
    dst_x0 = max(0, dx)
    dst_y0 = max(0, dy)
    copy_w = width - abs(dx)
    copy_h = height - abs(dy)
    if copy_w > 0 and copy_h > 0:
        shifted[dst_y0 : dst_y0 + copy_h, dst_x0 : dst_x0 + copy_w] = mask[src_y0 : src_y0 + copy_h, src_x0 : src_x0 + copy_w]
    return shifted


def _components(mask: np.ndarray, min_area: int) -> list[dict[str, Any]]:
    labels, count = connected_components(mask)
    regions: list[dict[str, Any]] = []
    for component in range(1, count + 1):
        region = labels == component
        area = int(np.count_nonzero(region))
        if area < min_area:
            continue
        ys, xs = np.nonzero(region)
        box = [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1]
        regions.append({"label_id": component, "mask": region, "area_pixels": area, "bbox_xyxy": box})
    return regions


def _boundary(mask: np.ndarray) -> np.ndarray:
    padded = np.pad(mask, 1, mode="constant", constant_values=False)
    eroded = mask.copy()
    height, width = mask.shape
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            eroded &= padded[1 + dy : 1 + dy + height, 1 + dx : 1 + dx + width]
    return mask & ~eroded


def compare_repeat_survey(
    earlier_mask: np.ndarray,
    later_mask: np.ndarray,
    *,
    earlier_inspection_id: str,
    later_inspection_id: str,
    earlier_observation_id: str,
    later_observation_id: str,
    asset_id: str,
    component_id: str,
    registration: dict[str, Any] | None,
    gsd_m: float | None = None,
    gsd_uncertainty_m: float | None = None,
    pixel_sigma_px: float = 0.5,
    lighting_difference: dict[str, Any] | None = None,
    model_versions: dict[str, Any] | None = None,
    reviewer_state: str = "pending_review",
    min_region_pixels: int = 12,
    area_change_fraction: float = 0.2,
    category_threshold: float = 0.6,
) -> dict[str, Any]:
    earlier = np.asarray(earlier_mask, dtype=bool)
    later = np.asarray(later_mask, dtype=bool)
    if earlier.ndim != 2 or later.ndim != 2:
        raise InputValidationError("change masks must be two-dimensional", stage="change")
    base_record: dict[str, Any] = {
        "record_type": "AssetChangeRecord",
        "record_id": f"{asset_id}:{component_id}:{earlier_inspection_id}->{later_inspection_id}",
        "earlier_inspection_id": earlier_inspection_id,
        "later_inspection_id": later_inspection_id,
        "earlier_observation_id": earlier_observation_id,
        "later_observation_id": later_observation_id,
        "asset_id": asset_id,
        "component_id": component_id,
        "registration": registration,
        "reviewer_state": reviewer_state,
        "lighting_difference": lighting_difference,
        "model_versions": model_versions,
        "non_claims": [
            "not_visible_in_followup does not mean repaired",
            "observed visual change is not an engineering diagnosis",
            "this record compares fixed-asset surveys only and is not a moving-entity trajectory",
        ],
    }
    if earlier.shape != later.shape:
        return {
            **base_record,
            "comparison_status": "comparison_unreliable",
            "status_reasons": ["shape_mismatch"],
            "transform_uncertainty": None,
            "observed_surface_difference": None,
            "area_measurement": None,
            "changes": [{"change_class": "comparison_unreliable", "reason": "shape_mismatch"}],
            "human_review_status": "required",
        }
    if registration is None or registration.get("status") != "registered":
        status = registration.get("status") if isinstance(registration, dict) else "registration_missing"
        reasons = list(registration.get("reason_codes", [])) if isinstance(registration, dict) else ["registration_missing"]
        return {
            **base_record,
            "comparison_status": "comparison_unreliable",
            "status_reasons": sorted(set(reasons)) or ["registration_not_usable"],
            "registration_status": status,
            "transform_uncertainty": None,
            "observed_surface_difference": None,
            "area_measurement": None,
            "changes": [{"change_class": "comparison_unreliable", "reason": "registration_not_usable"}],
            "human_review_status": "required",
        }
    transform = registration.get("transform") or {}
    dx = int(transform.get("dx", 0))
    dy = int(transform.get("dy", 0))
    aligned_later = _apply_translation(later, dx, dy)
    overlap_mask = _apply_translation(np.ones_like(later, dtype=bool), dx, dy)
    overlap_pixels = int(np.count_nonzero(overlap_mask))
    if overlap_pixels == 0:
        return {
            **base_record,
            "comparison_status": "comparison_unreliable",
            "status_reasons": ["empty_overlap_after_registration"],
            "transform_uncertainty": None,
            "observed_surface_difference": None,
            "area_measurement": None,
            "changes": [{"change_class": "comparison_unreliable", "reason": "empty_overlap_after_registration"}],
            "human_review_status": "required",
        }
    earlier_overlap = earlier & overlap_mask
    later_overlap = aligned_later & overlap_mask
    intersection = int(np.count_nonzero(earlier_overlap & later_overlap))
    union = int(np.count_nonzero(earlier_overlap | later_overlap))
    iou = float(intersection / union) if union else 1.0
    boundary_earlier = _boundary(earlier_overlap)
    boundary_later = _boundary(later_overlap)
    boundary_difference = int(np.count_nonzero(boundary_earlier ^ boundary_later))
    earlier_area = int(np.count_nonzero(earlier_overlap))
    later_area = int(np.count_nonzero(later_overlap))
    area_delta_fraction = float((later_area - earlier_area) / earlier_area) if earlier_area > 0 else (1.0 if later_area > 0 else 0.0)
    earlier_regions = _components(earlier_overlap, min_region_pixels)
    later_regions = _components(later_overlap, min_region_pixels)
    matched_later: set[int] = set()
    changes: list[dict[str, Any]] = []
    for previous in earlier_regions:
        best_index = -1
        best_overlap = 0.0
        previous_area = int(previous["area_pixels"])
        for index, candidate in enumerate(later_regions):
            if index in matched_later:
                continue
            overlap = int(np.count_nonzero(previous["mask"] & candidate["mask"]))
            if overlap == 0:
                continue
            overlap_ratio = float(overlap / max(previous_area, 1))
            if overlap_ratio > best_overlap:
                best_overlap = overlap_ratio
                best_index = index
        if best_index < 0 or best_overlap < category_threshold:
            changes.append(
                {
                    "change_class": "not_visible_in_followup",
                    "earlier_bbox_xyxy": previous["bbox_xyxy"],
                    "later_bbox_xyxy": None,
                    "mask_overlap": round(best_overlap, 6),
                    "earlier_area_pixels": previous_area,
                    "later_area_pixels": 0,
                    "note": "not visible in the follow-up image; this is not a repair claim",
                }
            )
            continue
        matched_later.add(best_index)
        current = later_regions[best_index]
        current_area = int(current["area_pixels"])
        ratio = float(current_area / max(previous_area, 1))
        if ratio > 1.0 + area_change_fraction:
            change_class = "apparent_area_increase"
        elif ratio < 1.0 - area_change_fraction:
            change_class = "apparent_area_decrease"
        else:
            change_class = "previously_observed_candidate"
        changes.append(
            {
                "change_class": change_class,
                "earlier_bbox_xyxy": previous["bbox_xyxy"],
                "later_bbox_xyxy": current["bbox_xyxy"],
                "mask_overlap": round(best_overlap, 6),
                "area_ratio": round(ratio, 6),
                "earlier_area_pixels": previous_area,
                "later_area_pixels": current_area,
            }
        )
    for index, candidate in enumerate(later_regions):
        if index in matched_later:
            continue
        changes.append(
            {
                "change_class": "new_visual_candidate",
                "earlier_bbox_xyxy": None,
                "later_bbox_xyxy": candidate["bbox_xyxy"],
                "mask_overlap": 0.0,
                "earlier_area_pixels": 0,
                "later_area_pixels": int(candidate["area_pixels"]),
            }
        )
    if not changes:
        comparison_status = "previously_observed_candidate" if max(earlier_area, later_area) == 0 else "comparison_complete_no_classified_change"
    elif any(item["change_class"] == "new_visual_candidate" for item in changes):
        comparison_status = "new_visual_candidate"
    elif any(item["change_class"] == "not_visible_in_followup" for item in changes):
        comparison_status = "not_visible_in_followup"
    else:
        comparison_status = changes[0]["change_class"]
    area_measurement: dict[str, Any] | None = None
    if gsd_m is not None and gsd_m > 0:
        earlier_metric = propagate_metric_uncertainty(float(np.sqrt(earlier_area)), gsd_m=gsd_m, gsd_uncertainty_m=gsd_uncertainty_m, pixel_sigma_px=pixel_sigma_px)
        later_metric = propagate_metric_uncertainty(float(np.sqrt(later_area)), gsd_m=gsd_m, gsd_uncertainty_m=gsd_uncertainty_m, pixel_sigma_px=pixel_sigma_px)
        area_measurement = {
            "status": "estimated" if earlier_metric["status"] == "estimated" and later_metric["status"] == "estimated" else "unavailable",
            "earlier_area_m2": round(float(np.sqrt(earlier_area)) ** 2 * gsd_m * gsd_m, 6) if earlier_metric["status"] == "estimated" else None,
            "later_area_m2": round(float(np.sqrt(later_area)) ** 2 * gsd_m * gsd_m, 6) if later_metric["status"] == "estimated" else None,
            "basis": "pixel_area_times_gsd_squared",
            "gsd_m": gsd_m,
            "gsd_uncertainty_m": gsd_uncertainty_m,
            "scale_dependent": True,
        }
    return {
        **base_record,
        "comparison_status": comparison_status,
        "status_reasons": [],
        "registration_status": "registered",
        "transform_uncertainty": {
            "residual_mean_abs": registration.get("residual_mean_abs"),
            "confidence": registration.get("confidence"),
            "overlap_fraction": round(overlap_pixels / float(earlier.size), 6),
            "control_point_count": registration.get("control_point_count"),
            "inlier_ratio": registration.get("inlier_ratio"),
        },
        "observed_surface_difference": {
            "mask_iou": round(iou, 6),
            "boundary_difference_pixels": boundary_difference,
            "earlier_area_pixels": earlier_area,
            "later_area_pixels": later_area,
            "area_delta_fraction": round(area_delta_fraction, 6),
            "lighting_difference": lighting_difference,
            "comparison_status": comparison_status,
        },
        "area_measurement": area_measurement,
        "changes": changes,
        "human_review_status": "required" if changes else "pending_review",
    }
