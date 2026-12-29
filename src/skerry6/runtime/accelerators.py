from __future__ import annotations

import importlib
from typing import Any

ACCELERATOR_ROLES = {
    "tensorrt": "optional NVIDIA inference runtime",
    "triton": "optional GPU kernel JIT compiler",
    "cuvs": "optional NVIDIA vector search",
    "mojo": "optional Modular MAX accelerator experiment",
    "onnxruntime": "optional portable inference runtime",
}


def probe_accelerators() -> dict[str, dict[str, Any]]:
    from skerry6.runtime.device import cuda_available

    report: dict[str, dict[str, Any]] = {}
    cuda_ok = cuda_available()
    report["cuda"] = {
        "role": "optional NVIDIA compute backend",
        "available": cuda_ok,
        "version": None,
        "reason": None if cuda_ok else "cuda runtime not detected",
    }
    for name, role in ACCELERATOR_ROLES.items():
        try:
            module = importlib.import_module(name)
        except Exception:
            report[name] = {"role": role, "available": False, "version": None, "reason": "package not installed"}
            continue
        report[name] = {
            "role": role,
            "available": True,
            "version": str(getattr(module, "__version__", "unknown")),
            "reason": None,
        }
    report["cpu"] = {"role": "default reference backend", "available": True, "version": None, "reason": None}
    return report


def accelerator_summary() -> dict[str, bool]:
    return {name: bool(info["available"]) for name, info in probe_accelerators().items()}
