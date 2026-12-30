from __future__ import annotations

from datetime import UTC, datetime
from typing import Any, Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, model_validator

from skerry6.utils.errors import CalibrationError

DISTORTION_MODELS = ("plumb_bob", "rational", "fisheye", "none")


class ReprojectionStats(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    mean: float = Field(ge=0.0)
    median: float = Field(ge=0.0)
    p95: float = Field(ge=0.0)
    maximum: float = Field(ge=0.0)
    sample_count: int = Field(gt=0)

    @model_validator(mode="after")
    def check_order(self) -> ReprojectionStats:
        if not (self.mean <= self.p95 <= self.maximum + 1e-12):
            raise ValueError("reprojection statistics are not ordered")
        if self.median > self.p95 + 1e-12:
            raise ValueError("median must not exceed p95")
        return self


class CameraCalibration(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    calibration_id: str = Field(min_length=1)
    camera_make: str | None = None
    camera_model: str | None = None
    lens_id: str | None = None
    image_width: int = Field(gt=0)
    image_height: int = Field(gt=0)
    intrinsic_matrix: list[list[float]]
    distortion_model: Literal["plumb_bob", "rational", "fisheye", "none"] = "plumb_bob"
    distortion_coefficients: list[float] = Field(default_factory=list)
    board_columns: int | None = Field(default=None, gt=1)
    board_rows: int | None = Field(default=None, gt=1)
    square_size_m: float | None = Field(default=None, gt=0.0)
    calibration_image_count: int = Field(default=0, ge=0)
    reprojection: ReprojectionStats | None = None
    tool: str = "skerry6.calibration"
    tool_version: str = "0.22.0"
    calibration_date: str = Field(default_factory=lambda: datetime.now(UTC).isoformat())
    status: Literal["validated", "provisional", "unvalidated"] = "unvalidated"
    held_out_validation: bool = False
    notes: str | None = None

    @model_validator(mode="after")
    def check_matrix(self) -> CameraCalibration:
        matrix = self.intrinsic_matrix
        if len(matrix) != 3 or any(len(row) != 3 for row in matrix):
            raise ValueError("intrinsic_matrix must be 3x3")
        fx, skew, cx = matrix[0]
        _, fy, cy = matrix[1]
        _, _, bottom = matrix[2]
        if not (fx > 0 and fy > 0):
            raise ValueError("focal lengths must be positive")
        if abs(bottom - 1.0) > 1e-9 or skew != 0.0 or matrix[1][0] != 0.0:
            raise ValueError("intrinsic_matrix must have zero skew and unit bottom-right element")
        if not (0.0 <= cx <= self.image_width and 0.0 <= cy <= self.image_height):
            raise ValueError("principal point lies outside the image")
        if self.distortion_model == "none" and self.distortion_coefficients:
            raise ValueError("distortion-free model must have no coefficients")
        if self.distortion_model == "plumb_bob" and len(self.distortion_coefficients) not in (0, 4, 5, 8, 12, 14):
            raise ValueError("plumb_bob expects 0, 4, 5, 8, 12 or 14 coefficients")
        if self.distortion_model == "fisheye" and len(self.distortion_coefficients) != 4:
            raise ValueError("fisheye expects 4 coefficients")
        if not np.all(np.isfinite(np.asarray(self.distortion_coefficients or [0.0], dtype=float))):
            raise ValueError("distortion coefficients must be finite")
        return self

    def k_matrix(self) -> np.ndarray:
        return np.asarray(self.intrinsic_matrix, dtype=np.float64)

    def scaled_to(self, width: int, height: int) -> CameraCalibration:
        if width <= 0 or height <= 0:
            raise CalibrationError("target resolution must be positive", stage="calibration")
        sx = width / self.image_width
        sy = height / self.image_height
        matrix = self.k_matrix().copy()
        matrix[0, 0] *= sx
        matrix[1, 1] *= sy
        matrix[0, 2] *= sx
        matrix[1, 2] *= sy
        payload = self.model_dump()
        payload.update(
            {
                "calibration_id": f"{self.calibration_id}_scaled_{width}x{height}",
                "image_width": width,
                "image_height": height,
                "intrinsic_matrix": matrix.tolist(),
                "status": "provisional",
                "held_out_validation": False,
            }
        )
        return CameraCalibration.model_validate(payload)

    def validation_issues(self, max_mean_error_px: float = 0.5, max_p95_error_px: float = 1.0, min_images: int = 10) -> list[str]:
        issues: list[str] = []
        if self.calibration_image_count < min_images:
            issues.append("insufficient_calibration_images")
        if self.reprojection is None:
            issues.append("missing_reprojection_statistics")
        else:
            if self.reprojection.mean > max_mean_error_px:
                issues.append("mean_reprojection_error_too_high")
            if self.reprojection.p95 > max_p95_error_px:
                issues.append("p95_reprojection_error_too_high")
        if not self.held_out_validation:
            issues.append("missing_held_out_validation")
        if self.status != "validated":
            issues.append("status_not_validated")
        return issues

    def meets_metric_requirements(self) -> bool:
        return self.status == "validated" and self.held_out_validation and not self.validation_issues()


def validate_calibration_payload(payload: dict[str, Any]) -> dict[str, Any]:
    try:
        record = CameraCalibration.model_validate(payload)
    except Exception as exc:
        raise CalibrationError("calibration record is invalid", stage="calibration", details={"reason": str(exc)[:300]}) from exc
    issues = record.validation_issues()
    return {
        "calibration_id": record.calibration_id,
        "schema_valid": True,
        "metric_eligible": record.meets_metric_requirements(),
        "issues": issues,
        "image_width": record.image_width,
        "image_height": record.image_height,
        "distortion_model": record.distortion_model,
    }
