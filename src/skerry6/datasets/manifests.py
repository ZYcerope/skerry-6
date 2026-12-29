from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from skerry6.utils.errors import DatasetError

ALLOWED_COMMERCIAL_LICENSES = ("CC-BY-4.0", "CC0-1.0", "MIT", "Apache-2.0", "Proprietary-Internally-Owned")
NON_COMMERCIAL_TOKENS = ("NC", "NONCOMMERCIAL", "NON-COMMERCIAL")


class DatasetCard(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    dataset_id: str = Field(min_length=1)
    display_name: str = Field(min_length=1)
    publisher: str = Field(min_length=1)
    source_url: str = Field(min_length=1)
    doi: str | None = None
    version: str | None = None
    retrieval_date: str | None = None
    license_id: str = Field(min_length=1)
    license_url: str | None = None
    commercial_use: Literal["approved", "conditional", "prohibited", "unknown"] = "unknown"
    redistribution: Literal["allowed", "attribution_required", "share_alike", "prohibited", "unknown"] = "unknown"
    attribution: str | None = None
    capture_devices: list[str] = Field(default_factory=list)
    annotation_type: str | None = None
    label_schema: list[str] = Field(default_factory=list)
    known_limitations: list[str] = Field(default_factory=list)
    split_method: str | None = None
    manifest_hash: str | None = None
    privacy_review: Literal["completed", "pending", "not_required"] = "pending"
    review_date: str | None = None
    verified_locally: bool = False

    @field_validator("license_id")
    @classmethod
    def check_license(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("license_id must not be empty")
        return value.strip()


def is_noncommercial_license(license_id: str) -> bool:
    upper = license_id.upper()
    return any(token in upper for token in NON_COMMERCIAL_TOKENS)


def validate_dataset_card(payload: dict[str, Any]) -> dict[str, Any]:
    try:
        card = DatasetCard.model_validate(payload)
    except Exception as exc:
        raise DatasetError("dataset card is invalid", stage="dataset", details={"reason": str(exc)[:300]}) from exc
    issues: list[str] = []
    commercial_ok = card.commercial_use == "approved" and card.license_id in ALLOWED_COMMERCIAL_LICENSES and not is_noncommercial_license(card.license_id)
    if is_noncommercial_license(card.license_id):
        issues.append("noncommercial_license_detected")
    if card.commercial_use != "approved":
        issues.append("commercial_use_not_approved")
    if card.license_id not in ALLOWED_COMMERCIAL_LICENSES:
        issues.append("license_not_on_allowlist")
    if card.privacy_review != "completed" and card.privacy_review != "not_required":
        issues.append("privacy_review_pending")
    if not card.attribution and card.redistribution == "attribution_required":
        issues.append("missing_attribution")
    return {
        "dataset_id": card.dataset_id,
        "schema_valid": True,
        "commercial_eligible": commercial_ok and not issues,
        "issues": issues,
        "license_id": card.license_id,
        "commercial_use": card.commercial_use,
    }


def assert_commercial_training_allowed(payload: dict[str, Any]) -> None:
    report = validate_dataset_card(payload)
    if not report["commercial_eligible"]:
        raise DatasetError("dataset is not eligible for commercial training", stage="dataset", details={"issues": report["issues"], "dataset_id": report["dataset_id"]})
