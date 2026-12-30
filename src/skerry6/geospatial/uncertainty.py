from __future__ import annotations

import math
from typing import Any


def ground_sampling_distance(
    *,
    sensor_pixel_pitch_m: float | None = None,
    focal_length_m: float | None = None,
    working_distance_m: float | None = None,
    sensor_pixel_pitch_um: float | None = None,
    focal_length_mm: float | None = None,
    scale_basis: str | None = None,
) -> dict[str, Any]:
    pitch_m = sensor_pixel_pitch_m if sensor_pixel_pitch_m is not None else (sensor_pixel_pitch_um / 1_000_000.0 if sensor_pixel_pitch_um is not None else None)
    focal_m = focal_length_m if focal_length_m is not None else (focal_length_mm / 1000.0 if focal_length_mm is not None else None)
    reasons: list[str] = []
    if pitch_m is None or not math.isfinite(pitch_m) or pitch_m <= 0:
        reasons.append("invalid_sensor_pixel_pitch")
    if focal_m is None or not math.isfinite(focal_m) or focal_m <= 0:
        reasons.append("invalid_focal_length")
    if working_distance_m is None or not math.isfinite(working_distance_m) or working_distance_m <= 0:
        reasons.append("invalid_working_distance")
    if reasons:
        return {"valid": False, "gsd_m": None, "reason_codes": reasons, "basis": "camera_geometry", "scale_provenance": scale_basis}
    assert pitch_m is not None and focal_m is not None and working_distance_m is not None
    gsd = pitch_m * working_distance_m / focal_m
    return {
        "valid": True,
        "gsd_m": gsd,
        "mm_per_pixel": gsd * 1000.0,
        "reason_codes": [],
        "basis": "pinhole_camera_geometry_planar_surface",
        "scale_provenance": scale_basis,
        "assumptions": ["planar_surface_perpendicular_to_optical_axis", "no_lens_distortion_residual_applied"],
    }


def propagate_metric_uncertainty(
    pixel_value: float,
    *,
    gsd_m: float | None,
    gsd_uncertainty_m: float | None = None,
    pixel_sigma_px: float = 0.5,
    unit: str = "m",
) -> dict[str, Any]:
    reasons: list[str] = []
    if not math.isfinite(pixel_value) or pixel_value < 0:
        reasons.append("invalid_pixel_value")
    if gsd_m is None or not math.isfinite(gsd_m) or gsd_m <= 0:
        reasons.append("invalid_scale_basis")
    if pixel_sigma_px < 0 or not math.isfinite(pixel_sigma_px):
        reasons.append("invalid_pixel_uncertainty")
    if gsd_uncertainty_m is not None and (not math.isfinite(gsd_uncertainty_m) or gsd_uncertainty_m < 0):
        reasons.append("invalid_scale_uncertainty")
    if reasons:
        return {
            "status": "unavailable",
            "reason_codes": reasons,
            "value": None,
            "uncertainty": None,
            "unit": unit,
            "method": "linear_scale_with_quadrature_uncertainty",
        }
    assert gsd_m is not None
    value_m = pixel_value * gsd_m
    pixel_component = gsd_m * pixel_sigma_px
    scale_component = pixel_value * gsd_uncertainty_m if gsd_uncertainty_m is not None else 0.0
    combined = math.sqrt(pixel_component * pixel_component + scale_component * scale_component)
    result: dict[str, Any] = {
        "status": "estimated",
        "reason_codes": [],
        "value": value_m,
        "uncertainty": combined,
        "unit": unit,
        "pixel_component_m": pixel_component,
        "scale_component_m": scale_component,
        "method": "linear_scale_with_quadrature_uncertainty",
        "gsd_m": gsd_m,
        "gsd_uncertainty_m": gsd_uncertainty_m,
        "pixel_sigma_px": pixel_sigma_px,
        "note": "visual image-space measurement uncertainty; not an engineering tolerance",
    }
    if unit == "m":
        result["mm_per_pixel"] = gsd_m * 1000.0
    return result


def horizontal_uncertainty_m(
    *,
    gsd_m: float | None,
    pixel_sigma_px: float = 0.5,
    control_uncertainty_m: float | None = None,
) -> dict[str, Any]:
    reasons: list[str] = []
    if gsd_m is None or not math.isfinite(gsd_m) or gsd_m <= 0:
        reasons.append("invalid_scale_basis")
    if pixel_sigma_px < 0 or not math.isfinite(pixel_sigma_px):
        reasons.append("invalid_pixel_uncertainty")
    if control_uncertainty_m is not None and (not math.isfinite(control_uncertainty_m) or control_uncertainty_m < 0):
        reasons.append("invalid_control_uncertainty")
    if reasons:
        return {"available": False, "reason_codes": reasons, "horizontal_m": None}
    assert gsd_m is not None
    pixel_component = gsd_m * pixel_sigma_px
    control_component = control_uncertainty_m or 0.0
    combined = math.sqrt(pixel_component * pixel_component + control_component * control_component)
    return {
        "available": True,
        "reason_codes": [],
        "horizontal_m": combined,
        "pixel_component_m": pixel_component,
        "control_component_m": control_component,
        "method": "quadrature_pixel_and_control_uncertainty",
    }


def validate_scale_inputs(pixels_per_unit: float | None, provenance: str | None) -> dict[str, Any]:
    reasons: list[str] = []
    if pixels_per_unit is None or not math.isfinite(pixels_per_unit) or pixels_per_unit <= 0:
        reasons.append("invalid_pixels_per_unit")
    if not provenance or not provenance.strip():
        reasons.append("missing_scale_provenance")
    if reasons:
        return {"valid": False, "reason_codes": reasons}
    return {"valid": True, "reason_codes": [], "pixels_per_unit": float(pixels_per_unit) if pixels_per_unit is not None else None}
