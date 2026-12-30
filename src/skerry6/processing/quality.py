from __future__ import annotations

from typing import Any

import numpy as np

from skerry6.config.settings import QualityThresholds
from skerry6.processing.color import ensure_rgb


def _to_gray(image: np.ndarray) -> np.ndarray:
    rgb = ensure_rgb(image).astype(np.float32)
    return 0.299 * rgb[:, :, 0] + 0.587 * rgb[:, :, 1] + 0.114 * rgb[:, :, 2]


def _laplacian_variance(gray: np.ndarray) -> float:
    if gray.shape[0] < 3 or gray.shape[1] < 3:
        return 0.0
    center = gray[1:-1, 1:-1]
    laplacian = (
        4.0 * center
        - gray[:-2, 1:-1]
        - gray[2:, 1:-1]
        - gray[1:-1, :-2]
        - gray[1:-1, 2:]
    )
    return float(np.var(laplacian))


def _tenengrad(gray: np.ndarray) -> float:
    if gray.shape[0] < 2 or gray.shape[1] < 2:
        return 0.0
    gx = np.diff(gray, axis=1)
    gy = np.diff(gray, axis=0)
    gx_energy = float(np.mean(gx * gx))
    gy_energy = float(np.mean(gy * gy))
    return gx_energy + gy_energy


def _gradient_anisotropy(gray: np.ndarray) -> float:
    if gray.shape[0] < 2 or gray.shape[1] < 2:
        return 0.0
    gx = np.diff(gray, axis=1)
    gy = np.diff(gray, axis=0)
    ex = float(np.mean(gx * gx))
    ey = float(np.mean(gy * gy))
    total = ex + ey
    if total <= 1e-12:
        return 0.0
    return abs(ex - ey) / total


def _noise_estimate(gray: np.ndarray) -> float:
    if gray.shape[0] < 3 or gray.shape[1] < 3:
        return 0.0
    center = gray[1:-1, 1:-1]
    neighbors = (
        gray[:-2, 1:-1]
        + gray[2:, 1:-1]
        + gray[1:-1, :-2]
        + gray[1:-1, 2:]
    ) / 4.0
    residual = center - neighbors
    return float(1.4826 * np.median(np.abs(residual - np.median(residual))))


def _blockiness(gray: np.ndarray) -> float:
    height, width = gray.shape
    if height < 16 or width < 16:
        return 0.0
    horizontal = np.abs(np.diff(gray, axis=1))
    vertical = np.abs(np.diff(gray, axis=0))
    h_boundary_idx = np.arange(7, horizontal.shape[1], 8)
    h_interior_mask = np.ones(horizontal.shape[1], dtype=bool)
    h_interior_mask[h_boundary_idx] = False
    v_boundary_idx = np.arange(7, vertical.shape[0], 8)
    v_interior_mask = np.ones(vertical.shape[0], dtype=bool)
    v_interior_mask[v_boundary_idx] = False
    boundary_values = np.concatenate([horizontal[:, h_boundary_idx].ravel(), vertical[v_boundary_idx, :].ravel()])
    interior_values = np.concatenate([horizontal[:, h_interior_mask].ravel(), vertical[v_interior_mask, :].ravel()])
    if interior_values.size == 0 or boundary_values.size == 0:
        return 0.0
    interior_mean = float(np.mean(interior_values))
    boundary_mean = float(np.mean(boundary_values))
    if boundary_mean <= 1e-9:
        return 0.0
    return max(0.0, (boundary_mean - interior_mean) / boundary_mean)


def _illumination_range(gray: np.ndarray) -> float:
    height, width = gray.shape
    rows = max(1, min(4, height))
    cols = max(1, min(4, width))
    means: list[float] = []
    for r in range(rows):
        y0 = (height * r) // rows
        y1 = max(y0 + 1, (height * (r + 1)) // rows)
        for c in range(cols):
            x0 = (width * c) // cols
            x1 = max(x0 + 1, (width * (c + 1)) // cols)
            means.append(float(np.mean(gray[y0:y1, x0:x1])))
    if len(means) < 2:
        return 0.0
    return max(means) - min(means)


def _color_balance(gray_means: list[float]) -> float:
    if not gray_means:
        return 1.0
    low = min(gray_means)
    high = max(gray_means)
    if high <= 1e-9:
        return 1.0
    return low / high


def assess_image_quality(
    image: np.ndarray,
    thresholds: QualityThresholds | None = None,
    *,
    task: str = "surface_segmentation",
    calibration_status: str = "not_supplied",
    min_defect_pixels: int = 2,
    ground_sampling_distance_m: float | None = None,
) -> dict[str, Any]:
    settings = thresholds or QualityThresholds()
    if image.ndim < 2:
        raise ValueError("image must have at least two dimensions")
    rgb = ensure_rgb(image)
    height, width = int(rgb.shape[0]), int(rgb.shape[1])
    from skerry6.runtime.cppbridge import cpp_quality_signals

    native = cpp_quality_signals(rgb) if rgb.ndim == 3 and rgb.shape[2] == 3 else None
    if native is not None:
        (
            mean_luma,
            std_luma,
            p05,
            p50,
            p95,
            dark_fraction,
            bright_fraction,
            blur_score,
            tenengrad,
            anisotropy,
            noise,
            blockiness,
            illumination_range,
            channel_r,
            channel_g,
            channel_b,
        ) = native
        glare_fraction = bright_fraction
        channel_means = [channel_r, channel_g, channel_b]
    else:
        gray = _to_gray(rgb)
        mean_luma = float(np.mean(gray))
        std_luma = float(np.std(gray))
        p05, p50, p95 = (float(v) for v in np.percentile(gray, [5.0, 50.0, 95.0]))
        dark_fraction = float(np.mean(gray <= 5.0))
        bright_fraction = float(np.mean(gray >= 250.0))
        glare_fraction = float(np.mean(gray >= 250.0))
        blur_score = _laplacian_variance(gray)
        tenengrad = _tenengrad(gray)
        anisotropy = _gradient_anisotropy(gray)
        noise = _noise_estimate(gray)
        blockiness = _blockiness(gray)
        illumination_range = _illumination_range(gray)
        channel_means = [float(np.mean(rgb[:, :, index])) for index in range(3)]
    color_balance = _color_balance(channel_means)
    short_edge = min(height, width)
    megapixels = float(height * width) / 1_000_000.0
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
    if anisotropy >= 0.85 and tenengrad >= 1.0:
        warnings.append("likely_motion_blur")
    if noise >= 4.0:
        warnings.append("high_noise")
    if blockiness >= 0.25:
        warnings.append("compression_artifacts")
    if illumination_range >= 80.0:
        warnings.append("uneven_illumination")
    calibration_ok = calibration_status in ("validated",)
    if calibration_status in ("stale", "mismatched", "provisional", "unvalidated"):
        warnings.append("calibration_not_validated")
    defect_margin_px = float(short_edge) / float(max(1, min_defect_pixels))
    if min_defect_pixels > 0 and defect_margin_px < 8.0:
        warnings.append("insufficient_resolution_for_target_defect")
    signals: dict[str, Any] = {
        "width": width,
        "height": height,
        "short_edge": short_edge,
        "megapixels": round(megapixels, 6),
        "mean_luma": round(mean_luma, 4),
        "median_luma": round(p50, 4),
        "std_luma": round(std_luma, 4),
        "p05_luma": round(p05, 4),
        "p95_luma": round(p95, 4),
        "laplacian_variance": round(blur_score, 4),
        "tenengrad": round(tenengrad, 4),
        "gradient_anisotropy": round(anisotropy, 4),
        "noise_sigma_estimate": round(noise, 4),
        "blockiness": round(blockiness, 4),
        "illumination_range": round(illumination_range, 4),
        "color_balance_ratio": round(color_balance, 4),
        "dark_clipped_fraction": round(dark_fraction, 6),
        "bright_clipped_fraction": round(bright_fraction, 6),
        "glare_fraction": round(glare_fraction, 6),
        "contrast_std": round(std_luma, 4),
        "ground_sampling_distance_m": ground_sampling_distance_m,
        "defect_margin_px": round(defect_margin_px, 4),
    }
    thin_block = [
        code
        for code in warnings
        if code
        in {
            "likely_blur",
            "likely_motion_blur",
            "underexposed",
            "overexposed",
            "shadow_clipping",
            "highlight_clipping",
            "glare",
            "low_contrast",
            "high_noise",
            "compression_artifacts",
            "uneven_illumination",
            "low_resolution_for_thin_surface",
            "insufficient_resolution_for_target_defect",
            "calibration_not_validated",
        }
    ]
    object_block = [code for code in warnings if code == "low_resolution"]
    object_assessment = "accept" if not object_block else "request_recapture"
    if warnings and not object_block:
        object_assessment = "accept_with_warning"
    if any(code in {"likely_blur", "underexposed", "overexposed"} for code in warnings):
        object_assessment = "request_recapture"
    task_assessment: dict[str, dict[str, Any]] = {
        "object_detection": {"recommendation": object_assessment, "reasons": sorted(set(warnings))},
    }
    if len(thin_block) >= 2 or "likely_blur" in thin_block or "low_resolution_for_thin_surface" in thin_block or "insufficient_resolution_for_target_defect" in thin_block:
        thin_rec = "request_recapture"
    elif thin_block:
        thin_rec = "require_review"
    else:
        thin_rec = "accept"
    task_assessment["surface_segmentation"] = {"recommendation": thin_rec, "reasons": sorted(set(thin_block))}
    quality_only_rec = "reject" if object_assessment == "request_recapture" else ("review" if warnings else "accept")
    task_assessment["quality_only"] = {"recommendation": quality_only_rec, "reasons": sorted(set(warnings))}
    requested = task if task in task_assessment else "surface_segmentation"
    calibration_block = ["calibration_missing_or_invalid"] if (not calibration_ok and calibration_status != "not_supplied") else []
    recommendation = task_assessment[requested]["recommendation"]
    measured = [
        "short_edge",
        "megapixels",
        "mean_luma",
        "std_luma",
        "laplacian_variance",
        "tenengrad",
        "gradient_anisotropy",
        "noise_sigma_estimate",
        "blockiness",
        "illumination_range",
        "color_balance_ratio",
        "dark_clipped_fraction",
        "bright_clipped_fraction",
        "glare_fraction",
    ]
    not_measured = [
        "lens_distortion_residual_without_calibration",
        "occlusion_type",
        "duplicate_frame",
        "crack_depth",
        "subsurface_condition",
    ]
    trace = [
        {"step": "color_normalization", "operation": "ensure_rgb", "deterministic": True},
        {"step": "luminance", "operation": "bt601_weighted_sum", "deterministic": True},
        {"step": "sharpness", "operation": "laplacian_variance_and_tenengrad", "deterministic": True},
        {"step": "noise", "operation": "median_absolute_deviation_highpass", "deterministic": True},
        {"step": "compression", "operation": "block_boundary_discontinuity", "deterministic": True},
        {"step": "exposure", "operation": "clipping_fractions_and_percentiles", "deterministic": True},
        {"step": "recommendation", "operation": "threshold_gate", "task": requested, "deterministic": True},
    ]
    return {
        "signals": signals,
        "warnings": sorted(set(warnings)),
        "task_assessment": task_assessment,
        "recommendation": recommendation,
        "reason_codes": sorted(set(thin_block)),
        "calibration_status": calibration_status,
        "calibration_block_codes": calibration_block,
        "measured_signals": measured,
        "unmeasured_signals": not_measured,
        "thresholds": settings.model_dump(),
        "processing_trace": trace,
        "status": "ok" if not warnings else "flagged",
    }
