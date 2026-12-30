from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

from skerry6.geospatial.crs import parse_crs
from skerry6.geospatial.uncertainty import horizontal_uncertainty_m
from skerry6.utils.errors import GeospatialError

CONTROL_TYPES: dict[str, dict[str, Any]] = {
    "none": {"supports_absolute_accuracy": False, "typical_absolute_m": None},
    "scale_bar": {"supports_absolute_accuracy": False, "typical_absolute_m": None},
    "consumer_gnss": {"supports_absolute_accuracy": True, "typical_absolute_m": 5.0},
    "rtk_ppk": {"supports_absolute_accuracy": True, "typical_absolute_m": 0.05},
    "surveyed_control": {"supports_absolute_accuracy": True, "typical_absolute_m": 0.02},
}


def image_to_world_accuracy_report(
    *,
    gsd_m: float | None,
    gsd_uncertainty_m: float | None,
    pixel_sigma_px: float,
    control_type: str,
    control_uncertainty_m: float | None,
    control_point_count: int = 0,
    reprojection_p95_px: float | None = None,
    crs: str | None = None,
) -> dict[str, Any]:
    reasons: list[str] = []
    if control_type not in CONTROL_TYPES:
        reasons.append("unknown_control_type")
    if gsd_m is None or not math.isfinite(gsd_m) or gsd_m <= 0:
        reasons.append("invalid_ground_sampling_distance")
    if gsd_uncertainty_m is None or not math.isfinite(gsd_uncertainty_m) or gsd_uncertainty_m < 0:
        reasons.append("missing_or_invalid_gsd_uncertainty")
    if control_uncertainty_m is None or not math.isfinite(control_uncertainty_m) or control_uncertainty_m < 0:
        reasons.append("missing_control_uncertainty")
    if control_type in ("rtk_ppk", "surveyed_control") and control_point_count < 3:
        reasons.append("insufficient_control_points")
    if crs is not None:
        try:
            parse_crs(crs)
        except GeospatialError:
            reasons.append("invalid_crs")
    relative = horizontal_uncertainty_m(gsd_m=gsd_m, pixel_sigma_px=pixel_sigma_px, control_uncertainty_m=0.0)
    absolute = horizontal_uncertainty_m(gsd_m=gsd_m, pixel_sigma_px=pixel_sigma_px, control_uncertainty_m=control_uncertainty_m)
    if reasons:
        return {
            "valid": False,
            "status": "unavailable",
            "reason_codes": sorted(set(reasons)),
            "relative_accuracy": relative,
            "absolute_accuracy": absolute,
            "accuracy_type": "none",
            "survey_grade_claim": False,
            "crs": crs,
        }
    supports_absolute = bool(CONTROL_TYPES[control_type]["supports_absolute_accuracy"])
    abs_uncertainty = absolute["horizontal_m"]
    assert isinstance(abs_uncertainty, float)
    if not supports_absolute or control_type in ("none", "scale_bar"):
        classification = "relative_accuracy_only"
    elif control_type == "consumer_gnss":
        classification = "estimated_consumer_grade"
    elif abs_uncertainty <= 0.05 and control_point_count >= 3:
        classification = "survey_controlled_estimate"
    else:
        classification = "estimated_horizontal"
    reasons_out: list[str] = []
    if reprojection_p95_px is not None and reprojection_p95_px > 2.0:
        reasons_out.append("reprojection_error_high")
    if control_type in ("rtk_ppk", "surveyed_control") and control_point_count < 5:
        reasons_out.append("sparse_control_network")
    return {
        "valid": True,
        "status": "estimated",
        "reason_codes": reasons_out,
        "crs": crs,
        "control_type": control_type,
        "control_point_count": control_point_count,
        "ground_sampling_distance_m": gsd_m,
        "ground_sampling_distance_uncertainty_m": gsd_uncertainty_m,
        "relative_accuracy": {
            **relative,
            "definition": "image-space measurement precision propagated through declared ground sampling distance",
        },
        "absolute_accuracy": {
            **absolute,
            "definition": "image-space precision combined with control or pose uncertainty at the reference location",
            "depends_on_control_type": control_type,
        },
        "accuracy_type": classification,
        "reprojection_p95_px": reprojection_p95_px,
        "survey_grade_claim": classification == "survey_controlled_estimate",
        "warnings": ["do_not_claim_survey_grade_from_consumer_gnss_or_single_uncalibrated_image"] if classification != "survey_controlled_estimate" else [],
        "quality_report": {
            "gates": {
                "scale_valid": True,
                "control_type_known": True,
                "control_points_sufficient": control_point_count >= 3 or control_type not in ("rtk_ppk", "surveyed_control"),
                "uncertainty_declared": True,
            },
            "reason_codes": reasons_out,
        },
    }


def validate_control_points(points: Sequence[dict[str, Any]], *, crs: str | None = None, min_points: int = 3, max_residual_px: float = 2.0) -> dict[str, Any]:
    issues: list[str] = []
    if crs is not None:
        try:
            parse_crs(crs)
        except GeospatialError:
            issues.append("invalid_crs")
    if len(points) < min_points:
        issues.append("too_few_control_points")
    pixel_xs: list[float] = []
    pixel_ys: list[float] = []
    residuals: list[float] = []
    for point in points:
        pixel = point.get("pixel")
        world = point.get("world")
        if not isinstance(pixel, (list, tuple)) or len(pixel) != 2:
            issues.append("invalid_pixel_coordinate")
            continue
        if not isinstance(world, (list, tuple)) or len(world) not in (2, 3):
            issues.append("invalid_world_coordinate")
            continue
        try:
            px, py = float(pixel[0]), float(pixel[1])
            floats = [float(v) for v in world]
        except (TypeError, ValueError):
            issues.append("non_numeric_coordinate")
            continue
        if not all(math.isfinite(v) for v in (px, py, *floats)):
            issues.append("non_finite_coordinate")
            continue
        pixel_xs.append(px)
        pixel_ys.append(py)
        residual = point.get("residual_px")
        if residual is not None:
            try:
                value = float(residual)
            except (TypeError, ValueError):
                issues.append("invalid_residual")
                continue
            if not math.isfinite(value) or value < 0:
                issues.append("invalid_residual")
                continue
            residuals.append(value)
            if value > max_residual_px:
                issues.append("residual_above_threshold")
    if pixel_xs and (max(pixel_xs) - min(pixel_xs) <= 0 or max(pixel_ys) - min(pixel_ys) <= 0):
        issues.append("control_points_collinear_or_clustered")
    mean_residual = sum(residuals) / len(residuals) if residuals else None
    max_residual = max(residuals) if residuals else None
    return {
        "valid": not issues,
        "issues": sorted(set(issues)),
        "crs": crs,
        "control_point_count": len(points),
        "pixel_extent": [max(pixel_xs) - min(pixel_xs), max(pixel_ys) - min(pixel_ys)] if pixel_xs else None,
        "residual_mean_px": round(mean_residual, 6) if mean_residual is not None else None,
        "residual_max_px": round(max_residual, 6) if max_residual is not None else None,
        "residual_threshold_px": max_residual_px,
    }
