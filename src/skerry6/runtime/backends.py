from __future__ import annotations

import importlib
from typing import Any

OPTIONAL_MODULES = {
    "numpy": "numpy",
    "pillow": "PIL",
    "pydantic": "pydantic",
    "torch": "torch",
    "opencv": "cv2",
    "pyproj": "pyproj",
    "av": "av",
    "rfdetr": "rfdetr",
    "onnxruntime": "onnxruntime",
    "tensorrt": "tensorrt",
    "triton": "triton",
    "cuvs": "cuvs",
    "mojo": "mojo",
    "skerry6native": "skerry6native",
}


def probe_backends() -> dict[str, Any]:
    capabilities: dict[str, Any] = {}
    for name, module_name in OPTIONAL_MODULES.items():
        try:
            module = importlib.import_module(module_name)
        except Exception:
            capabilities[name] = {"available": False, "version": None}
            continue
        capabilities[name] = {"available": True, "version": str(getattr(module, "__version__", "unknown"))}
    from skerry6.runtime.native import active_tiling_backend

    capabilities["active_geometry_backend"] = "python"
    capabilities["active_tiling_backend"] = active_tiling_backend()
    return capabilities


def require_capability(name: str) -> None:
    if name not in OPTIONAL_MODULES:
        raise KeyError(f"unknown capability: {name}")
    if not probe_backends()[name]["available"]:
        raise RuntimeError(f"optional capability is not installed: {name}")
