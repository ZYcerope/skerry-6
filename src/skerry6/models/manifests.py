from __future__ import annotations

import re
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from skerry6.utils.errors import LicenseError

EXCLUDED_FAMILY_TOKENS = ("yolo", "ultralytics")
APPROVED_WEIGHT_LICENSES = ("Apache-2.0", "MIT", "BSD-3-Clause", "CC-BY-4.0", "Proprietary-Internal")
COMMERCIAL_STATUSES = ("approved", "conditional", "prohibited", "unknown")
SHA256_PATTERN = re.compile(r"^[0-9a-f]{64}$")


class ModelManifest(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    model_id: str = Field(min_length=1)
    model_version: str = Field(min_length=1)
    architecture_family: str = Field(min_length=1)
    architecture_version: str | None = None
    weight_source_url: str | None = None
    weight_retrieved_at: str | None = None
    weight_sha256: str | None = None
    code_license: str = Field(min_length=1)
    weight_license: str = Field(min_length=1)
    commercial_status: Literal["approved", "conditional", "prohibited", "unknown"] = "unknown"
    dataset_refs: list[str] = Field(default_factory=list)
    input_color_space: str = "RGB"
    input_height: int = Field(gt=0)
    input_width: int = Field(gt=0)
    normalization_mean: list[float] = Field(default_factory=lambda: [0.485, 0.456, 0.406])
    normalization_std: list[float] = Field(default_factory=lambda: [0.229, 0.224, 0.225])
    interpolation: str = "bilinear"
    output_schema: str = "detection.v1"
    label_map: dict[int, str] = Field(default_factory=dict)
    precision: str = "fp32"
    supported_backends: list[str] = Field(default_factory=lambda: ["pytorch_cpu"])
    limitations: list[str] = Field(default_factory=list)
    intended_domain: str = "visible_surface_inspection"
    evaluation_dataset_id: str | None = None
    split_manifest_hash: str | None = None
    fine_tuned_from: str | None = None
    calibration_status: str = "uncalibrated"

    @field_validator("weight_sha256")
    @classmethod
    def check_digest(cls, value: str | None) -> str | None:
        if value is None:
            return None
        if not SHA256_PATTERN.match(value):
            raise ValueError("weight_sha256 must be a 64-character lowercase hex digest")
        return value

    @field_validator("architecture_family")
    @classmethod
    def reject_excluded_family(cls, value: str) -> str:
        lowered = value.lower()
        for token in EXCLUDED_FAMILY_TOKENS:
            if token in lowered:
                raise ValueError(f"excluded model family: {token}")
        return value

    @field_validator("normalization_mean", "normalization_std")
    @classmethod
    def check_norm(cls, value: list[float]) -> list[float]:
        if len(value) != 3:
            raise ValueError("normalization vectors must have three entries")
        return value


def assert_commercial_eligible(manifest: ModelManifest) -> None:
    if manifest.weight_license not in APPROVED_WEIGHT_LICENSES:
        raise LicenseError(
            "weight license is not on the commercial allowlist",
            stage="modelmanifest",
            details={"model_id": manifest.model_id, "weight_license": manifest.weight_license},
        )
    if manifest.commercial_status != "approved":
        raise LicenseError(
            "model commercial status is not approved",
            stage="modelmanifest",
            details={"model_id": manifest.model_id, "commercial_status": manifest.commercial_status},
        )


def validate_manifest_payload(payload: dict[str, Any]) -> dict[str, Any]:
    try:
        manifest = ModelManifest.model_validate(payload)
    except Exception as exc:
        raise LicenseError("model manifest is invalid", stage="modelmanifest", details={"reason": str(exc)[:300]}) from exc
    issues: list[str] = []
    if manifest.weight_sha256 is None:
        issues.append("missing_weight_digest")
    if manifest.commercial_status != "approved":
        issues.append("commercial_status_not_approved")
    if manifest.weight_license not in APPROVED_WEIGHT_LICENSES:
        issues.append("weight_license_not_allowlisted")
    if manifest.calibration_status == "uncalibrated":
        issues.append("confidence_uncalibrated")
    return {
        "model_id": manifest.model_id,
        "schema_valid": True,
        "commercial_eligible": not issues,
        "issues": issues,
        "code_license": manifest.code_license,
        "weight_license": manifest.weight_license,
        "commercial_status": manifest.commercial_status,
    }
