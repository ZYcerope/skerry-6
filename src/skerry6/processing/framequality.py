from __future__ import annotations

from typing import Any

import numpy as np

from skerry6.config.settings import QualityThresholds
from skerry6.processing.color import ensure_rgb


def _laplacian_variance(gray: np.ndarray) -> float:
    center = gray[1:-1, 1:-1]
    laplacian = (
        4.0 * center
        - gray[:-2, 1:-1]
        - gray[2:, 1:-1]
        - gray[1:-1, :-2]
        - gray[1:-1, 2:]
    )
    return float(np.var(laplacian))


def _to_gray(array: np.ndarray) -> np.ndarray:
    rgb = ensure_rgb(array).astype(np.float32)
    return 0.299 * rgb[:, :, 0] + 0.587 * rgb[:, :, 1] + 0.114 * rgb[:, :, 2]


def assess_frame_quality(image: np.ndarray, thresholds: QualityThresholds | None = None) -> dict[str, Any]:
    settings = thresholds or QualityThresholds()
    if image.ndim < 2:
        raise ValueError("image must have at least two dimensions")
    rgb = ensure_rgb(image)
    height, width = rgb.shape[0], rgb.shape[1]
    gray = _to_gray(rgb)
    mean_luma = float(np.mean(gray))
    std_luma = float(np.std(gray))
    dark_fraction = float(np.mean(gray <= 5.0))
    bright_fraction = float(np.mean(gray >= 250.0))
    glare_fraction = float(np.mean(gray >= 250.0))
    blur_score = _laplacian_variance(gray) if min(height, width) >= 3 else 0.0
    short_edge = min(height, width)
    signals: dict[str, Any] = {
        "width": width,
        "height": height,
        "short_edge": short_edge,
        "mean_luma": round(mean_luma, 4),
        "std_luma": round(std_luma, 4),
        "laplacian_variance": round(blur_score, 4),
        "dark_clipped_fraction": round(dark_fraction, 6),
        "bright_clipped_fraction": round(bright_fraction, 6),
        "glare_fraction": round(glare_fraction, 6),
        "contrast_std": round(std_luma, 4),
    }
    warnings: list[str] = []
    if blur_score < settings.blur_min_laplacian_variance:
        warnings.append("likely_blur")
    if mean_luma < settings.dark_mean_luma:
        warnings.append("underexposed")
    if mean_luma > settings.bright_mean_luma:
        warnings.append("overexposed")
    if dark_fraction > settings.clipped_dark_fraction_max:
        warnings.append("shadow_clipping")
    if bright_fraction > settings.clipped_bright_fraction_max:
        warnings.append("highlight_clipping")
    if glare_fraction > settings.glare_fraction_max:
        warnings.append("glare")
    if std_luma < settings.contrast_min_std:
        warnings.append("low_contrast")
    if short_edge < settings.min_effective_short_edge:
        warnings.append("low_resolution")
    if short_edge < settings.min_effective_short_edge_thin:
        warnings.append("low_resolution_for_thin_surface")

    task_assessment: dict[str, dict[str, Any]] = {}
    object_block = [code for code in warnings if code in {"low_resolution"}]
    object_assessment = "accept" if not object_block else "request_recapture"
    if warnings and not object_block:
        object_assessment = "accept_with_warning"
    task_assessment["object_detection"] = {"recommendation": object_assessment, "reasons": sorted(warnings)}

    thin_block = [
        code
        for code in warnings
        if code
        in {
            "likely_blur",
            "underexposed",
            "overexposed",
            "shadow_clipping",
            "highlight_clipping",
            "glare",
            "low_contrast",
            "low_resolution_for_thin_surface",
        }
    ]
    if len(thin_block) >= 2 or "likely_blur" in thin_block or "low_resolution_for_thin_surface" in thin_block:
        thin_rec = "request_recapture"
    elif thin_block:
        thin_rec = "require_review"
    else:
        thin_rec = "accept"
    task_assessment["surface_segmentation"] = {"recommendation": thin_rec, "reasons": sorted(thin_block)}

    measured = [
        "short_edge",
        "mean_luma",
        "std_luma",
        "laplacian_variance",
        "dark_clipped_fraction",
        "bright_clipped_fraction",
        "glare_fraction",
    ]
    not_measured = ["motion_blur_direction", "compression_artifact_model", "perspective_angle", "occlusion_type", "duplicate_frame"]
    return {
        "signals": signals,
        "warnings": sorted(warnings),
        "task_assessment": task_assessment,
        "measured_signals": measured,
        "unmeasured_signals": not_measured,
        "thresholds": settings.model_dump(),
        "status": "ok" if not warnings else "flagged",
    }
