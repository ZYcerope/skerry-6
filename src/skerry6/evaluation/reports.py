from __future__ import annotations

from typing import Any

from skerry6.evidence.export import atomic_write_json
from skerry6.evidence.hashing import canonical_digest
from skerry6.utils.errors import EvidenceError


def build_evaluation_report(evaluation_type: str, metrics: dict[str, Any], *, dataset_id: str | None = None, split_manifest_hash: str | None = None, code_version: str = "0.2.21", hardware: dict[str, Any] | None = None) -> dict[str, Any]:
    if evaluation_type not in ("detection", "segmentation", "calibration", "generalization"):
        raise EvidenceError("unknown evaluation type", stage="evaluation", details={"evaluation_type": evaluation_type})
    report: dict[str, Any] = {
        "report_schema_version": "1.0.0",
        "evaluation_type": evaluation_type,
        "code_version": code_version,
        "dataset_id": dataset_id,
        "split_manifest_hash": split_manifest_hash,
        "hardware": hardware or {},
        "metrics": metrics,
    }
    report["report_digest"] = canonical_digest(report)
    return report


def write_report(report: dict[str, Any], path: str) -> None:
    if "report_digest" not in report:
        raise EvidenceError("evaluation report has no digest", stage="evaluation")
    atomic_write_json(path, report)
