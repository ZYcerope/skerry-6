from __future__ import annotations

import importlib
import platform
import sys
from functools import lru_cache
from typing import Any


@lru_cache(maxsize=1)
def runtime_versions() -> dict[str, Any]:
    versions: dict[str, Any] = {
        "skerry6": "0.2.25",
        "python": platform.python_version(),
        "implementation": platform.python_implementation(),
        "platform": platform.platform(),
        "machine": platform.machine(),
    }
    for name in ("numpy", "PIL", "pydantic", "torch", "cv2", "pyproj", "onnx", "onnxruntime", "rfdetr"):
        try:
            module = importlib.import_module(name)
        except Exception:
            versions[name] = None
            continue
        versions[name] = getattr(module, "__version__", "unknown")
    versions["sys_executable"] = sys.executable
    return versions


def minimum_python_ok() -> bool:
    return sys.version_info >= (3, 11)
