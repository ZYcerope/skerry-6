from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from skerry6.camera.calibration import CameraCalibration
from skerry6.camera.geometry import ReferencePlane, pixel_to_world_on_plane
from skerry6.camera.pose import RigidTransform
from skerry6.geospatial.crs import parse_crs
from skerry6.geospatial.transforms import TransformChain, TransformStep, format_with_uncertainty
from skerry6.utils.errors import CalibrationError, GeospatialError, TransformError


@dataclass(frozen=True)
class GeospatialContext:
    calibration: CameraCalibration | None
    camera_to_world: RigidTransform | None
    plane: ReferencePlane | None
    local_crs: str | None
    horizontal_uncertainty_m: float | None
    control_provenance: str | None
    output_crs: str | None = None


def _unavailable(reasons: list[str]) -> dict[str, Any]:
    return {
        "available": False,
        "status": "unavailable",
        "reason_codes": sorted(set(reasons)),
        "geometry": None,
        "crs": None,
        "accuracy_type": "none",
        "uncertainty": None,
        "human_review_status": "pending_review",
    }


def associate_pixel_points(points_xy: np.ndarray, context: GeospatialContext) -> dict[str, Any]:
    reasons: list[str] = []
    if context.calibration is None:
        reasons.append("missing_calibration")
    elif context.calibration.status != "validated" or not context.calibration.held_out_validation:
        reasons.append("calibration_not_validated")
    if context.camera_to_world is None:
        reasons.append("missing_camera_pose")
    if context.plane is None:
        reasons.append("missing_scene_geometry_or_reference_plane")
    if not context.local_crs:
        reasons.append("missing_source_crs")
    if context.horizontal_uncertainty_m is None or context.horizontal_uncertainty_m <= 0:
        reasons.append("missing_uncertainty_model")
    if not context.control_provenance:
        reasons.append("missing_control_or_checkpoint_provenance")
    if reasons:
        return _unavailable(reasons)
    assert context.calibration is not None and context.camera_to_world is not None and context.plane is not None
    parse_crs(str(context.local_crs))
    try:
        world_points = pixel_to_world_on_plane(points_xy, context.calibration, context.camera_to_world, context.plane)
    except (CalibrationError, TransformError) as exc:
        return _unavailable([f"geometry_rejected:{type(exc).__name__}"])
    target_crs = context.output_crs or str(context.local_crs)
    if parse_crs(target_crs).kind == "geographic" and parse_crs(str(context.local_crs)).units == "metre":
        reasons.append("local_metric_crs_cannot_map_to_geographic_without_datum_transform")
        return _unavailable(reasons)
    chain = TransformChain(chain_id="pixel_to_world_plane_v1")
    chain = chain.append(TransformStep(source_crs=str(context.local_crs), target_crs=target_crs, method="identity_or_crs_transform"))
    coordinates: list[list[float]] = []
    for point in world_points:
        east, north = chain.apply(float(point[0]), float(point[1]))
        coordinates.append(
            [
                format_with_uncertainty(east, context.horizontal_uncertainty_m),
                format_with_uncertainty(north, context.horizontal_uncertainty_m),
            ]
        )
    return {
        "available": True,
        "status": "estimated",
        "reason_codes": [],
        "geometry_type": "Point",
        "coordinates": coordinates,
        "z_local_m": [round(float(point[2]), 4) for point in world_points],
        "crs": target_crs,
        "accuracy_type": "estimated_horizontal",
        "uncertainty": {
            "horizontal_m": context.horizontal_uncertainty_m,
            "vertical_m": None,
            "method": "reported_planar_assumption_not_survey_grade",
        },
        "calibration_id": context.calibration.calibration_id,
        "scene_geometry": "planar_reference_surface",
        "control_provenance": context.control_provenance,
        "transform_chain": chain.to_dict(),
        "human_review_status": "pending_review",
    }


def camera_position_record(latitude: float, longitude: float, source: str) -> dict[str, Any]:
    if not (-90.0 <= latitude <= 90.0 and -180.0 <= longitude <= 180.0):
        raise GeospatialError("latitude or longitude out of bounds", stage="association")
    return {
        "type": "camera_position_not_object_position",
        "crs": "EPSG:4326",
        "latitude": latitude,
        "longitude": longitude,
        "source": source,
        "is_object_coordinate": False,
        "precision_warning": "EXIF or GNSS camera position is approximate and does not locate detected objects",
    }
