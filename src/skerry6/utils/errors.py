from __future__ import annotations

from typing import Any


class SkerryError(Exception):
    code: str = "SKERRY_ERROR"
    exit_code: int = 70

    def __init__(self, message: str, *, stage: str | None = None, details: dict[str, Any] | None = None) -> None:
        super().__init__(message)
        self.message = message
        self.stage = stage
        self.details = details or {}

    def to_dict(self) -> dict[str, Any]:
        return {
            "error": type(self).__name__,
            "code": self.code,
            "message": self.message,
            "stage": self.stage,
            "details": self.details,
        }


class InputValidationError(SkerryError):
    code = "SKERRY_INPUT_INVALID"
    exit_code = 2


class UnsupportedFormatError(InputValidationError):
    code = "SKERRY_FORMAT_UNSUPPORTED"


class ResourceLimitError(InputValidationError):
    code = "SKERRY_RESOURCE_LIMIT"


class CalibrationError(SkerryError):
    code = "SKERRY_CALIBRATION_INVALID"
    exit_code = 3


class TransformError(SkerryError):
    code = "SKERRY_TRANSFORM_INVALID"
    exit_code = 4


class ModelError(SkerryError):
    code = "SKERRY_MODEL_ERROR"
    exit_code = 5


class LicenseError(SkerryError):
    code = "SKERRY_LICENSE_REJECTED"
    exit_code = 6


class EvidenceError(SkerryError):
    code = "SKERRY_EVIDENCE_INVALID"
    exit_code = 7


class GeospatialError(SkerryError):
    code = "SKERRY_GEOSPATIAL_INVALID"
    exit_code = 8


class DatasetError(SkerryError):
    code = "SKERRY_DATASET_INVALID"
    exit_code = 9


class PipelineError(SkerryError):
    code = "SKERRY_PIPELINE_ERROR"
    exit_code = 10
