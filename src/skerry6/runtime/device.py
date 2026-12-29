from __future__ import annotations

import importlib
from typing import Any


def cuda_available() -> bool:
    try:
        torch = importlib.import_module("torch")
    except Exception:
        return False
    return bool(torch.cuda.is_available())


def select_device(requested: str = "auto") -> str:
    if requested in ("cpu", "cuda"):
        if requested == "cuda" and not cuda_available():
            return "cpu"
        return requested
    return "cuda" if cuda_available() else "cpu"


def device_report(device: str) -> dict[str, Any]:
    info: dict[str, Any] = {"selected": device, "cuda_available": cuda_available()}
    try:
        torch = importlib.import_module("torch")
        info["torch_cuda_version"] = getattr(torch.version, "cuda", None)
    except Exception:
        info["torch_cuda_version"] = None
    return info
