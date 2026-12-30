from __future__ import annotations

import contextlib
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from skerry6.config.settings import ResourceLimits
from skerry6.evidence.hashing import sha256_file
from skerry6.io.metadatareader import detect_signature, read_image_metadata
from skerry6.processing.color import ensure_rgb
from skerry6.processing.orientation import apply_orientation, oriented_dimensions
from skerry6.utils.errors import InputValidationError, ResourceLimitError, UnsupportedFormatError

Image.MAX_IMAGE_PIXELS = None


def _fit_size(width: int, height: int, max_edge: int | None) -> tuple[int, int]:
    if max_edge is None:
        return width, height
    long_edge = max(width, height)
    if long_edge <= max_edge:
        return width, height
    scale = float(max_edge) / float(long_edge)
    return max(1, int(round(width * scale))), max(1, int(round(height * scale)))


def _decode(path: Path, preview_size: tuple[int, int] | None = None) -> np.ndarray:
    try:
        with Image.open(path) as image:
            if preview_size is not None:
                with contextlib.suppress(Exception):
                    image.draft("RGB", preview_size)
            image.load()
            if preview_size is not None:
                rgb_image = image.convert("RGB") if image.mode != "RGB" else image
                if rgb_image.size != preview_size:
                    rgb_image = rgb_image.resize(preview_size, Image.Resampling.BILINEAR)
                array = np.asarray(rgb_image)
            else:
                array = np.asarray(image)
    except Image.DecompressionBombError as exc:
        raise ResourceLimitError("decoded pixel count exceeds safety limit", stage="imageinput") from exc
    except Exception as exc:
        raise InputValidationError("image stream could not be decoded", stage="imageinput", details={"reason": type(exc).__name__}) from exc
    return ensure_rgb(array)


def load_image(path: str | Path, limits: ResourceLimits | None = None, *, apply_orientation_flag: bool = True, preview_max_edge: int | None = None) -> tuple[np.ndarray, dict[str, Any]]:
    settings = limits or ResourceLimits()
    target = Path(path)
    if not target.exists() or not target.is_file():
        raise InputValidationError("image file does not exist", stage="imageinput", details={"name": target.name})
    size_bytes = target.stat().st_size
    if size_bytes == 0:
        raise InputValidationError("image file is empty", stage="imageinput", details={"name": target.name})
    if size_bytes > settings.max_file_bytes:
        raise ResourceLimitError("file exceeds max_file_bytes", stage="imageinput", details={"bytes": size_bytes, "limit": settings.max_file_bytes})
    with open(target, "rb") as handle:
        header = handle.read(32)
    signature = detect_signature(header)
    if signature is None:
        raise UnsupportedFormatError("file signature is not a supported image format", stage="imageinput", details={"name": target.name})
    metadata = read_image_metadata(target)
    width = metadata.get("width")
    height = metadata.get("height")
    if not width or not height:
        raise InputValidationError("image dimensions could not be read", stage="imageinput", details={"name": target.name})
    if width > settings.max_width or height > settings.max_height:
        raise ResourceLimitError("image dimensions exceed limits", stage="imageinput", details={"width": width, "height": height})
    if width * height > settings.max_pixels:
        raise ResourceLimitError("image pixel count exceeds limits", stage="imageinput", details={"pixels": width * height})
    if width * height * 3 > settings.max_decoded_bytes:
        raise ResourceLimitError("decoded image memory exceeds limits", stage="imageinput", details={"bytes": width * height * 3})
    target_width, target_height = _fit_size(width, height, preview_max_edge)
    preview_size = (target_width, target_height) if (target_width, target_height) != (width, height) else None
    decoded = _decode(target, preview_size)
    if preview_size is None:
        if decoded.shape[0] != height or decoded.shape[1] != width:
            raise InputValidationError("decoded dimensions differ from header dimensions", stage="imageinput")
    else:
        if decoded.shape[0] != target_height or decoded.shape[1] != target_width:
            raise InputValidationError("preview dimensions differ from expected size", stage="imageinput")
    orientation = int(metadata.get("exif_orientation", 1))
    working = decoded
    if apply_orientation_flag and orientation != 1:
        working = apply_orientation(decoded, orientation)
    decoded_height, decoded_width = int(decoded.shape[0]), int(decoded.shape[1])
    oriented_width, oriented_height = oriented_dimensions(decoded_width, decoded_height, orientation if apply_orientation_flag else 1)
    preview_applied = preview_size is not None
    working_scale = round(float(max(oriented_width, oriented_height)) / float(max(width, height)), 6)
    record = {
        "asset_id": sha256_file(target),
        "source_name": target.name,
        "sha256": metadata["sha256"],
        "format": signature,
        "file_bytes": size_bytes,
        "source_width": width,
        "source_height": height,
        "working_width": oriented_width,
        "working_height": oriented_height,
        "exif_orientation": orientation,
        "orientation_applied": bool(apply_orientation_flag and orientation != 1),
        "preview_applied": preview_applied,
        "preview_max_edge": preview_max_edge if preview_applied else None,
        "working_scale": working_scale,
        "color_space": "RGB",
        "dtype": str(working.dtype),
        "make": metadata.get("make"),
        "model": metadata.get("model"),
        "focal_length_mm": metadata.get("focal_length_mm"),
        "timestamp": metadata.get("timestamp"),
        "timestamp_timezone_status": metadata.get("timestamp_timezone_status"),
        "gps": metadata.get("gps", {}),
        "metadata_warnings": metadata.get("metadata_warnings", []),
        "metadata_quality": "flagged" if metadata.get("metadata_warnings") else "ok",
    }
    return working, record
