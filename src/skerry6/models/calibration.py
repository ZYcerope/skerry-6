from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any, Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from skerry6.utils.errors import InputValidationError, ModelError


class ScoreCalibrationModel(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    method: Literal["platt", "identity"] = "platt"
    slope: float = 1.0
    intercept: float = 0.0
    status: Literal["calibrated", "uncalibrated", "insufficient_samples"] = "uncalibrated"
    sample_count: int = Field(ge=0)
    positive_count: int = Field(ge=0)
    ece: float | None = None
    brier: float | None = None
    reliability_bins: list[dict[str, Any]] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    validation_dataset_id: str | None = None
    calibration_version: str = "1.0.0"


def _sigmoid(value: np.ndarray) -> np.ndarray:
    clipped = np.clip(value, -60.0, 60.0)
    result: np.ndarray = np.asarray(1.0 / (1.0 + np.exp(-clipped)), dtype=np.float64)
    return result


def _logit(scores: np.ndarray) -> np.ndarray:
    clipped = np.clip(scores, 1e-4, 1.0 - 1e-4)
    result: np.ndarray = np.asarray(np.log(clipped / (1.0 - clipped)), dtype=np.float64)
    return result


def _expected_calibration_error(probabilities: np.ndarray, labels: np.ndarray, bins: int = 10) -> tuple[float, list[dict[str, Any]]]:
    edges = np.linspace(0.0, 1.0, bins + 1)
    total = float(labels.size) if labels.size else 1.0
    ece = 0.0
    reliability: list[dict[str, Any]] = []
    for index in range(bins):
        low = float(edges[index])
        high = float(edges[index + 1])
        if index == bins - 1:
            mask = (probabilities >= low) & (probabilities <= high)
        else:
            mask = (probabilities >= low) & (probabilities < high)
        count = int(np.count_nonzero(mask))
        if count == 0:
            reliability.append({"low": round(low, 4), "high": round(high, 4), "count": 0, "mean_confidence": None, "observed_frequency": None})
            continue
        mean_confidence = float(np.mean(probabilities[mask]))
        observed = float(np.mean(labels[mask]))
        ece += (count / total) * abs(mean_confidence - observed)
        reliability.append(
            {
                "low": round(low, 4),
                "high": round(high, 4),
                "count": count,
                "mean_confidence": round(mean_confidence, 6),
                "observed_frequency": round(observed, 6),
            }
        )
    return float(ece), reliability


def _fit_platt(raw_scores: np.ndarray, labels: np.ndarray) -> tuple[float, float]:
    features = _logit(raw_scores)
    slope = 1.0
    intercept = 0.0
    for _ in range(100):
        logits = slope * features + intercept
        probabilities = _sigmoid(logits)
        residual = probabilities - labels
        weights = np.maximum(probabilities * (1.0 - probabilities), 1e-9)
        gradient_slope = float(np.sum(residual * features))
        gradient_intercept = float(np.sum(residual))
        hessian_slope = float(np.sum(weights * features * features)) + 1e-6
        hessian_mixed = float(np.sum(weights * features))
        hessian_intercept = float(np.sum(weights)) + 1e-6
        determinant = hessian_slope * hessian_intercept - hessian_mixed * hessian_mixed
        if abs(determinant) < 1e-12:
            break
        step_slope = (hessian_intercept * gradient_slope - hessian_mixed * gradient_intercept) / determinant
        step_intercept = (hessian_slope * gradient_intercept - hessian_mixed * gradient_slope) / determinant
        slope -= step_slope
        intercept -= step_intercept
        if abs(step_slope) + abs(step_intercept) < 1e-8:
            break
    if not math.isfinite(slope) or not math.isfinite(intercept):
        return 1.0, 0.0
    return float(slope), float(intercept)


def fit_score_calibration(
    scores: Sequence[float],
    labels: Sequence[int],
    *,
    min_samples: int = 50,
    validation_dataset_id: str | None = None,
) -> ScoreCalibrationModel:
    raw = np.asarray(list(scores), dtype=np.float64)
    truth = np.asarray(list(labels), dtype=np.float64)
    if raw.ndim != 1 or truth.ndim != 1 or raw.size != truth.size:
        raise InputValidationError("scores and labels must be equal-length one-dimensional sequences", stage="calibration")
    if not np.all(np.isfinite(raw)):
        raise InputValidationError("scores must be finite", stage="calibration")
    if np.any((raw < 0.0) | (raw > 1.0)):
        raise InputValidationError("scores must lie in [0, 1]", stage="calibration")
    if np.any((truth != 0.0) & (truth != 1.0)):
        raise InputValidationError("labels must be 0 or 1", stage="calibration")
    sample_count = int(raw.size)
    positive_count = int(np.sum(truth))
    warnings: list[str] = []
    if sample_count < min_samples:
        warnings.append("insufficient_calibration_samples")
    if positive_count == 0 or positive_count == sample_count:
        warnings.append("single_class_calibration_data")
    if warnings:
        raw_probabilities = np.clip(raw, 0.0, 1.0)
        brier = float(np.mean((raw_probabilities - truth) ** 2)) if sample_count else None
        ece, reliability = _expected_calibration_error(raw_probabilities, truth) if sample_count else (None, [])
        return ScoreCalibrationModel(
            method="identity",
            slope=1.0,
            intercept=0.0,
            status="insufficient_samples",
            sample_count=sample_count,
            positive_count=positive_count,
            ece=round(ece, 6) if ece is not None else None,
            brier=round(brier, 6) if brier is not None else None,
            reliability_bins=reliability,
            warnings=warnings,
            validation_dataset_id=validation_dataset_id,
        )
    slope, intercept = _fit_platt(raw, truth)
    calibrated = _sigmoid(slope * _logit(raw) + intercept)
    ece, reliability = _expected_calibration_error(calibrated, truth)
    brier = float(np.mean((calibrated - truth) ** 2))
    return ScoreCalibrationModel(
        method="platt",
        slope=round(slope, 8),
        intercept=round(intercept, 8),
        status="calibrated",
        sample_count=sample_count,
        positive_count=positive_count,
        ece=round(ece, 6),
        brier=round(brier, 6),
        reliability_bins=reliability,
        warnings=[],
        validation_dataset_id=validation_dataset_id,
    )


def apply_score_calibration(model: ScoreCalibrationModel, score: float) -> float:
    if not math.isfinite(score) or score < 0.0 or score > 1.0:
        raise InputValidationError("score must be finite and in [0, 1]", stage="calibration")
    if model.status != "calibrated":
        return float(score)
    raw = np.asarray([score], dtype=np.float64)
    calibrated = _sigmoid(model.slope * _logit(raw) + model.intercept)
    return float(calibrated[0])


def validate_calibration_artifact(payload: dict[str, Any]) -> dict[str, Any]:
    try:
        model = ScoreCalibrationModel.model_validate(payload)
    except Exception as exc:
        raise ModelError("score calibration artifact is invalid", stage="calibration", details={"reason": str(exc)[:300]}) from exc
    issues: list[str] = []
    if model.status != "calibrated":
        issues.append("calibration_not_fitted")
    if model.sample_count <= 0:
        issues.append("missing_sample_count")
    if model.status == "calibrated" and model.ece is not None and model.ece > 0.2:
        issues.append("high_expected_calibration_error")
    return {
        "valid": True,
        "calibrated": model.status == "calibrated",
        "method": model.method,
        "sample_count": model.sample_count,
        "issues": issues,
        "ece": model.ece,
        "brier": model.brier,
    }
