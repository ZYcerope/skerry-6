from __future__ import annotations

from typing import Any

from skerry6.evidence.records import ModelProvenance
from skerry6.evidence.validation import validate_model_provenance
from skerry6.models.manifests import ModelManifest
from skerry6.models.taxonomy import DEFECT_TAXONOMY_VERSION
from skerry6.utils.errors import ModelError


def build_model_provenance(
    *,
    architecture: str,
    model_version: str,
    code_license: str,
    weight_license: str,
    checkpoint_sha256: str | None = None,
    source_repository: str | None = None,
    training_dataset_manifest: str | None = None,
    preprocessor_version: str | None = None,
    export_format: str = "none",
    precision: str = "fp32",
    quantization_calibration_reference: str | None = None,
    commercial_review_status: str = "unreviewed",
    experimental: bool = False,
    taxonomy_version: str = DEFECT_TAXONOMY_VERSION,
) -> dict[str, Any]:
    payload = {
        "architecture": architecture,
        "model_version": model_version,
        "checkpoint_sha256": checkpoint_sha256,
        "code_license": code_license,
        "weight_license": weight_license,
        "source_repository": source_repository,
        "training_dataset_manifest": training_dataset_manifest,
        "preprocessor_version": preprocessor_version,
        "export_format": export_format,
        "precision": precision,
        "quantization_calibration_reference": quantization_calibration_reference,
        "commercial_review_status": commercial_review_status,
        "experimental": experimental,
    }
    try:
        model = ModelProvenance.model_validate(payload)
    except Exception as exc:
        raise ModelError("model provenance is invalid", stage="provenance", details={"reason": str(exc)[:300]}) from exc
    record = model.model_dump()
    record["taxonomy_version"] = taxonomy_version
    report = validate_model_provenance(record)
    record["validation_issues"] = report["issues"]
    record["validation_warnings"] = report["warnings"]
    return record


def provenance_from_manifest(manifest: ModelManifest, *, source_repository: str | None = None) -> dict[str, Any]:
    review: str = "approved" if manifest.commercial_status == "approved" else manifest.commercial_status
    if manifest.commercial_status == "approved" and manifest.weight_license == "no_weights_reference_baseline":
        review = "approved_reference_only"
    return build_model_provenance(
        architecture=manifest.architecture_family,
        model_version=manifest.model_version,
        checkpoint_sha256=manifest.weight_sha256,
        code_license=manifest.code_license,
        weight_license=manifest.weight_license,
        source_repository=source_repository or manifest.weight_source_url,
        training_dataset_manifest=manifest.evaluation_dataset_id,
        preprocessor_version=manifest.output_schema,
        export_format="none",
        precision=manifest.precision,
        commercial_review_status=review if review in ("approved", "conditional", "prohibited", "unreviewed") else "unreviewed",
        experimental=manifest.calibration_status == "uncalibrated",
    )
