from __future__ import annotations

from typing import Any

import numpy as np

from skerry6.processing.color import ensure_rgb
from skerry6.utils.errors import InputValidationError


def _gray(image: np.ndarray) -> np.ndarray:
    rgb = ensure_rgb(image).astype(np.float32)
    return 0.299 * rgb[:, :, 0] + 0.587 * rgb[:, :, 1] + 0.114 * rgb[:, :, 2]


def _hann2d(height: int, width: int) -> np.ndarray:
    wy = np.hanning(height) if height > 1 else np.ones(1, dtype=np.float64)
    wx = np.hanning(width) if width > 1 else np.ones(1, dtype=np.float64)
    return np.outer(wy, wx)


def _phase_correlation(earlier: np.ndarray, later: np.ndarray) -> tuple[float, float, float]:
    height, width = earlier.shape
    window = _hann2d(height, width)
    a = (earlier - float(np.mean(earlier))) * window
    b = (later - float(np.mean(later))) * window
    fa = np.fft.fft2(a)
    fb = np.fft.fft2(b)
    cross = fa * np.conj(fb)
    magnitude = np.abs(cross)
    normalized = cross / np.maximum(magnitude, 1e-9)
    surface = np.real(np.fft.ifft2(normalized))
    flat_index = int(np.argmax(surface))
    peak_y, peak_x = divmod(flat_index, width)
    peak = float(surface[peak_y, peak_x])
    if peak_y > height // 2:
        peak_y -= height
    if peak_x > width // 2:
        peak_x -= width
    masked = surface.copy()
    masked[peak_y % height, peak_x % width] = float(np.min(surface))
    median = float(np.median(masked))
    std = float(np.std(masked))
    confidence = 0.0 if std <= 1e-12 else float((peak - median) / std)
    return float(peak_x), float(peak_y), confidence


def _shift(image: np.ndarray, dx: int, dy: int) -> np.ndarray:
    height, width = image.shape[:2]
    shifted = np.zeros_like(image)
    src_x0 = max(0, -dx)
    src_y0 = max(0, -dy)
    dst_x0 = max(0, dx)
    dst_y0 = max(0, dy)
    copy_w = width - abs(dx)
    copy_h = height - abs(dy)
    if copy_w <= 0 or copy_h <= 0:
        return shifted
    shifted[dst_y0 : dst_y0 + copy_h, dst_x0 : dst_x0 + copy_w] = image[src_y0 : src_y0 + copy_h, src_x0 : src_x0 + copy_w]
    return shifted


def _overlap_mask(height: int, width: int, dx: int, dy: int) -> np.ndarray:
    mask = np.zeros((height, width), dtype=bool)
    dst_x0 = max(0, dx)
    dst_y0 = max(0, dy)
    copy_w = width - abs(dx)
    copy_h = height - abs(dy)
    if copy_w > 0 and copy_h > 0:
        mask[dst_y0 : dst_y0 + copy_h, dst_x0 : dst_x0 + copy_w] = True
    return mask


def register_repeat_survey(
    earlier: np.ndarray,
    later: np.ndarray,
    *,
    min_confidence: float = 8.0,
    max_residual: float = 18.0,
    min_overlap_fraction: float = 0.5,
    max_shift_fraction: float = 0.25,
) -> dict[str, Any]:
    if earlier.ndim < 2 or later.ndim < 2:
        raise InputValidationError("registration images must have at least two dimensions", stage="registration")
    if earlier.shape[:2] != later.shape[:2]:
        return {
            "status": "registration_failed",
            "reason_codes": ["shape_mismatch"],
            "transform": None,
            "residual_mean_abs": None,
            "overlap_fraction": 0.0,
            "confidence": 0.0,
            "control_point_count": 0,
            "inlier_ratio": 0.0,
            "method": "phase_correlation_translation",
            "forced_alignment": False,
        }
    gray_earlier = _gray(earlier)
    gray_later = _gray(later)
    height, width = gray_earlier.shape
    if height < 8 or width < 8:
        return {
            "status": "registration_failed",
            "reason_codes": ["image_too_small"],
            "transform": None,
            "residual_mean_abs": None,
            "overlap_fraction": 0.0,
            "confidence": 0.0,
            "control_point_count": 0,
            "inlier_ratio": 0.0,
            "method": "phase_correlation_translation",
            "forced_alignment": False,
        }
    raw_dx, raw_dy, confidence = _phase_correlation(gray_earlier, gray_later)
    align_dx = int(round(raw_dx))
    align_dy = int(round(raw_dy))
    shifted = _shift(gray_later, align_dx, align_dy)
    overlap = _overlap_mask(height, width, align_dx, align_dy)
    overlap_fraction = float(np.count_nonzero(overlap)) / float(height * width)
    residual = float(np.mean(np.abs(gray_earlier[overlap] - shifted[overlap]))) if overlap_fraction > 0 else float("inf")
    shift_fraction = max(abs(align_dx) / float(width), abs(align_dy) / float(height))
    reasons: list[str] = []
    if confidence < min_confidence:
        reasons.append("low_phase_correlation_confidence")
    if overlap_fraction < min_overlap_fraction:
        reasons.append("insufficient_overlap")
    if shift_fraction > max_shift_fraction:
        reasons.append("shift_exceeds_allowance")
    if not np.isfinite(residual) or residual > max_residual:
        reasons.append("residual_above_threshold")
    if confidence < min_confidence * 0.5 or overlap_fraction < min_overlap_fraction * 0.5:
        status = "registration_failed"
    elif reasons:
        status = "registration_uncertain"
    else:
        status = "registered"
    normalized_confidence = float(1.0 / (1.0 + np.exp(-(confidence - min_confidence) / max(1.0, min_confidence / 4.0))))
    inlier_ratio = 0.0
    if overlap_fraction > 0:
        inlier_ratio = float(np.mean(np.abs(gray_earlier[overlap] - shifted[overlap]) <= max_residual))
    control_points = int(min(height, width) // 16)
    return {
        "status": status,
        "reason_codes": sorted(reasons),
        "transform": {
            "type": "translation_pixels",
            "apply_to": "later",
            "dx": align_dx,
            "dy": align_dy,
            "inverse_dx": -align_dx,
            "inverse_dy": -align_dy,
            "units": "pixel",
        },
        "residual_mean_abs": round(residual, 6) if np.isfinite(residual) else None,
        "residual_threshold": max_residual,
        "overlap_fraction": round(overlap_fraction, 6),
        "confidence": round(normalized_confidence, 6),
        "phase_peak_score": round(confidence, 6),
        "control_point_count": control_points,
        "inlier_ratio": round(inlier_ratio, 6),
        "method": "phase_correlation_translation",
        "forced_alignment": False,
        "note": "registration supports fixed-asset repeat surveys only; it does not track moving objects",
    }
