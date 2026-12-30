from __future__ import annotations

import importlib
from typing import Any

from skerry6.utils.errors import ModelError


def export_contract(model_id: str, weight_digest: str, opset: int = 17, dynamic_batch: bool = False) -> dict[str, Any]:
    if not weight_digest or len(weight_digest) != 64:
        raise ModelError("export requires a full SHA-256 weight digest", stage="export")
    if opset < 11:
        raise ModelError("opset must be at least 11", stage="export")
    return {
        "model_id": model_id,
        "weight_digest": weight_digest,
        "format": "onnx",
        "opset": opset,
        "dynamic_batch": dynamic_batch,
        "parity_required": True,
        "notes": "export is valid only after output parity against eager inference is demonstrated",
    }


def export_tensorrt_contract(gpu_arch: str, cuda_version: str, tensorrt_version: str, model_id: str, weight_digest: str, calibration_data_hash: str | None = None) -> dict[str, Any]:
    if not gpu_arch or not cuda_version or not tensorrt_version:
        raise ModelError("tensorrt export requires gpu architecture, cuda and tensorrt versions", stage="export")
    return {
        "model_id": model_id,
        "weight_digest": weight_digest,
        "format": "tensorrt",
        "target_gpu_architecture": gpu_arch,
        "cuda_version": cuda_version,
        "tensorrt_version": tensorrt_version,
        "calibration_data_hash": calibration_data_hash,
        "portable_across_devices": False,
        "generated_artifact": True,
    }


def onnxruntime_available() -> bool:
    try:
        importlib.import_module("onnxruntime")
    except Exception:
        return False
    return True


def parity_report(reference: dict[str, Any], candidate: dict[str, Any], tolerance: float = 1e-3) -> dict[str, Any]:
    if set(reference) != set(candidate):
        return {"passed": False, "reason": "output_keys_differ"}
    max_delta = 0.0
    for key in reference:
        ref_value = reference[key]
        cand_value = candidate[key]
        if isinstance(ref_value, (int, float)) and isinstance(cand_value, (int, float)):
            max_delta = max(max_delta, abs(float(ref_value) - float(cand_value)))
        elif list(ref_value) != list(cand_value):
            return {"passed": False, "reason": f"value_mismatch_in_{key}"}
    return {"passed": max_delta <= tolerance, "max_delta": round(max_delta, 8), "tolerance": tolerance}
