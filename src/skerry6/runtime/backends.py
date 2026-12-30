from __future__ import annotations

import importlib
from functools import lru_cache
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
    "cpp": "skerry6._nativecpp",
}


@lru_cache(maxsize=1)
def probe_backends() -> dict[str, Any]:
    from skerry6.runtime.cppbridge import cpp_available, cpp_version
    from skerry6.runtime.native import active_tiling_backend

    capabilities: dict[str, Any] = {}
    for name, module_name in OPTIONAL_MODULES.items():
        if name == "cpp":
            capabilities[name] = {"available": cpp_available(), "version": cpp_version()}
            continue
        try:
            module = importlib.import_module(module_name)
        except Exception:
            capabilities[name] = {"available": False, "version": None}
            continue
        capabilities[name] = {"available": True, "version": str(getattr(module, "__version__", "unknown"))}
    cpp_ready = bool(capabilities["cpp"]["available"])
    capabilities["active_geometry_backend"] = "cpp" if cpp_ready else "python"
    capabilities["active_boxindex_backend"] = "cpp" if cpp_ready else "python"
    capabilities["active_tracker_backend"] = "cpp" if cpp_ready else "python"
    capabilities["active_tiling_backend"] = active_tiling_backend()
    return capabilities


def require_capability(name: str) -> None:
    if name not in OPTIONAL_MODULES:
        raise KeyError(f"unknown capability: {name}")
    if not probe_backends()[name]["available"]:
        raise RuntimeError(f"optional capability is not installed: {name}")
