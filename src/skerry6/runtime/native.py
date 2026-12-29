from __future__ import annotations

import importlib
import os
from typing import Any

_NATIVE: Any | None = None
_PROBED = False


def _load() -> Any | None:
    global _NATIVE, _PROBED
    if _PROBED:
        return _NATIVE
    _PROBED = True
    if os.environ.get("SKERRY6_FORCE_PYTHON", "").lower() in ("1", "true", "yes"):
        return None
    try:
        module = importlib.import_module("skerry6native")
    except Exception:
        return None
    if not hasattr(module, "plan_tiles_native"):
        return None
    _NATIVE = module
    return _NATIVE


def native_available() -> bool:
    return _load() is not None


def native_module() -> Any | None:
    return _load()


def active_tiling_backend() -> str:
    return "rust" if native_available() else "python"


def native_plan_tiles(width: int, height: int, tile_size: int, overlap: int, max_tiles: int) -> list[tuple[int, int, int, int, int]] | None:
    module = _load()
    if module is None:
        return None
    from skerry6.utils.errors import ResourceLimitError

    try:
        return list(module.plan_tiles_native(int(width), int(height), int(tile_size), int(overlap), int(max_tiles)))
    except RuntimeError as exc:
        raise ResourceLimitError(str(exc), stage="tiling", details={"max_tiles": int(max_tiles)}) from exc


def native_box_iou(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float | None:
    module = _load()
    if module is None:
        return None
    return float(module.box_iou_native(a, b))


def native_encode_rle(mask: list[bool]) -> list[int] | None:
    module = _load()
    if module is None:
        return None
    return list(module.encode_rle_native(mask))


def native_decode_rle(counts: list[int], size: int) -> list[bool] | None:
    module = _load()
    if module is None:
        return None
    return list(module.decode_rle_native(counts, size))
