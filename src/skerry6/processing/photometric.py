from __future__ import annotations

import hashlib
from typing import Any

import numpy as np

from skerry6.processing.color import ensure_rgb, to_float01, to_uint8
from skerry6.utils.errors import InputValidationError


def _digest(array: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


def to_grayscale_rgb(image: np.ndarray) -> tuple[np.ndarray, dict[str, Any]]:
    rgb = ensure_rgb(image)
    gray = 0.299 * rgb[:, :, 0] + 0.587 * rgb[:, :, 1] + 0.114 * rgb[:, :, 2]
    result = np.repeat(np.clip(np.rint(gray), 0, 255).astype(np.uint8)[:, :, None], 3, axis=2)
    record = {
        "operation": "grayscale_bt601",
        "original_digest": _digest(rgb),
        "derived_digest": _digest(result),
        "invents_detail": False,
        "original_preserved": True,
    }
    return result, record


def apply_gamma(image: np.ndarray, gamma: float) -> tuple[np.ndarray, dict[str, Any]]:
    if not np.isfinite(gamma) or gamma <= 0.0:
        raise InputValidationError("gamma must be positive and finite", stage="photometric")
    rgb = ensure_rgb(image)
    corrected = np.power(to_float01(rgb), gamma)
    result = to_uint8(corrected)
    record = {
        "operation": "gamma",
        "gamma": float(gamma),
        "original_digest": _digest(rgb),
        "derived_digest": _digest(result),
        "invents_detail": False,
        "original_preserved": True,
    }
    return result, record


def normalize_illumination(
    image: np.ndarray,
    *,
    strength: float = 0.6,
    block_size: int = 64,
    target_level: float = 128.0,
) -> tuple[np.ndarray, dict[str, Any]]:
    if not 0.0 <= strength <= 1.0:
        raise InputValidationError("strength must be in [0, 1]", stage="photometric")
    if block_size < 4:
        raise InputValidationError("block_size must be at least 4", stage="photometric")
    if not np.isfinite(target_level) or target_level <= 0.0:
        raise InputValidationError("target_level must be positive", stage="photometric")
    rgb = ensure_rgb(image)
    height, width = rgb.shape[0], rgb.shape[1]
    radius = max(1, block_size // 2)
    padded = np.pad(rgb.astype(np.float32), ((radius, radius), (radius, radius), (0, 0)), mode="reflect")
    cumulative = np.cumsum(np.cumsum(padded, axis=0), axis=1)
    cumulative = np.pad(cumulative, ((1, 0), (1, 0), (0, 0)), mode="constant")
    size = 2 * radius + 1
    y0 = np.arange(height)
    x0 = np.arange(width)
    y1 = y0 + size
    x1 = x0 + size
    total = (
        cumulative[np.ix_(y1, x1)]
        - cumulative[np.ix_(y0, x1)]
        - cumulative[np.ix_(y1, x0)]
        + cumulative[np.ix_(y0, x0)]
    )
    local_mean = total / float(size * size)
    gain = target_level / np.maximum(local_mean, 1.0)
    gain = np.clip(gain, 0.25, 4.0)
    blended_gain = 1.0 + strength * (gain - 1.0)
    flattened = np.clip(rgb.astype(np.float32) * blended_gain, 0.0, 255.0)
    result = np.rint(flattened).astype(np.uint8)
    record = {
        "operation": "local_illumination_flatten",
        "strength": float(strength),
        "block_size": int(block_size),
        "target_level": float(target_level),
        "gain_clip": [0.25, 4.0],
        "original_digest": _digest(rgb),
        "derived_digest": _digest(result),
        "invents_detail": False,
        "original_preserved": True,
        "note": "display-independent gain normalization; original image remains the evidence source",
    }
    return result, record


def denoise_median3(image: np.ndarray) -> tuple[np.ndarray, dict[str, Any]]:
    rgb = ensure_rgb(image)
    padded = np.pad(rgb, ((1, 1), (1, 1), (0, 0)), mode="reflect")
    height, width = rgb.shape[0], rgb.shape[1]
    stack = np.stack(
        [padded[dy : dy + height, dx : dx + width, :] for dy in range(3) for dx in range(3)],
        axis=0,
    )
    result = np.median(stack, axis=0).astype(np.uint8)
    record = {
        "operation": "median_filter_3x3",
        "original_digest": _digest(rgb),
        "derived_digest": _digest(result),
        "invents_detail": False,
        "original_preserved": True,
    }
    return result, record


def compare_predictions(
    original_mask: np.ndarray,
    normalized_mask: np.ndarray,
    *,
    max_changed_fraction: float = 0.05,
) -> dict[str, Any]:
    original = np.asarray(original_mask, dtype=bool)
    normalized = np.asarray(normalized_mask, dtype=bool)
    if original.ndim != 2 or original.shape != normalized.shape:
        raise InputValidationError("masks must be two-dimensional with equal shape", stage="photometric")
    changed = original ^ normalized
    changed_pixels = int(np.count_nonzero(changed))
    total = int(original.size)
    changed_fraction = float(changed_pixels / total) if total else 0.0
    created = int(np.count_nonzero(normalized & ~original))
    removed = int(np.count_nonzero(original & ~normalized))
    return {
        "changed_pixels": changed_pixels,
        "created_pixels": created,
        "removed_pixels": removed,
        "changed_fraction": round(changed_fraction, 8),
        "max_changed_fraction": float(max_changed_fraction),
        "exceeds_tolerance": bool(changed_fraction > max_changed_fraction),
        "warning": "normalization_alters_prediction_substantially" if changed_fraction > max_changed_fraction else None,
    }
