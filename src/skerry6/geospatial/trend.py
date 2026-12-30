from __future__ import annotations

import math
from collections.abc import Sequence
from datetime import UTC, datetime
from itertools import combinations
from typing import Any

import numpy as np

from skerry6.utils.errors import InputValidationError

T_CRITICAL_95 = {
    1: 12.706,
    2: 4.303,
    3: 3.182,
    4: 2.776,
    5: 2.571,
    6: 2.447,
    7: 2.365,
    8: 2.306,
    9: 2.262,
    10: 2.228,
    11: 2.201,
    12: 2.179,
    13: 2.160,
    14: 2.145,
    15: 2.131,
    16: 2.120,
    17: 2.110,
    18: 2.101,
    19: 2.093,
    20: 2.086,
    21: 2.080,
    22: 2.074,
    23: 2.069,
    24: 2.064,
    25: 2.060,
    26: 2.056,
    27: 2.052,
    28: 2.048,
    29: 2.045,
    30: 2.042,
}

CONDITION_PHRASES = (
    "trend estimate is decision-support evidence only",
    "visual condition trend does not establish structural capacity or safety",
    "human review is required before any maintenance action",
)


def _parse_day(observation: dict[str, Any]) -> float:
    if "day" in observation:
        value = float(observation["day"])
        if not math.isfinite(value):
            raise InputValidationError("observation day must be finite", stage="trend")
        return value
    if "timestamp" in observation:
        text = str(observation["timestamp"])
        try:
            parsed = datetime.fromisoformat(text.replace("Z", "+00:00"))
        except ValueError as exc:
            raise InputValidationError("observation timestamp is not ISO-8601", stage="trend", details={"timestamp": text}) from exc
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=UTC)
        return (parsed - datetime(1970, 1, 1, tzinfo=UTC)).total_seconds() / 86400.0
    raise InputValidationError("observation requires day or timestamp", stage="trend")


def _theil_sen(times: np.ndarray, values: np.ndarray) -> tuple[float, float, list[float]]:
    slopes: list[float] = []
    for i, j in combinations(range(times.size), 2):
        dt = float(times[j] - times[i])
        if abs(dt) > 1e-12:
            slopes.append(float((values[j] - values[i]) / dt))
    if not slopes:
        raise InputValidationError("time values must not all be identical", stage="trend")
    ordered = sorted(slopes)
    slope = float(np.median(ordered))
    intercept = float(np.median(values - slope * times))
    n = int(times.size)
    pair_count = len(ordered)
    variance = (n * (n - 1) * (2 * n + 5)) / 18.0
    k = (pair_count - 1.96 * math.sqrt(variance)) / 2.0
    lower_index = max(0, min(pair_count - 1, int(math.floor(k))))
    upper_index = max(0, min(pair_count - 1, int(math.ceil(pair_count - 1 - k))))
    return slope, intercept, [ordered[lower_index], ordered[upper_index]]


def _linear_ols(times: np.ndarray, values: np.ndarray) -> tuple[float, float, list[float], float]:
    n = int(times.size)
    mean_t = float(np.mean(times))
    mean_v = float(np.mean(values))
    centered_t = times - mean_t
    centered_v = values - mean_v
    denominator = float(np.sum(centered_t * centered_t))
    if denominator <= 1e-12:
        raise InputValidationError("time values must not all be identical", stage="trend")
    slope = float(np.sum(centered_t * centered_v) / denominator)
    intercept = float(mean_v - slope * mean_t)
    residual = values - (slope * times + intercept)
    degrees = max(1, n - 2)
    standard_error = float(math.sqrt(float(np.sum(residual * residual)) / degrees / denominator))
    critical = T_CRITICAL_95.get(degrees, 1.96)
    margin = critical * standard_error
    return slope, intercept, [slope - margin, slope + margin], standard_error


def estimate_condition_trend(
    observations: Sequence[dict[str, Any]],
    *,
    min_samples: int = 3,
    method: str = "theil_sen",
    condition_variable: str = "visible_surface_condition_area_fraction",
    asset_id: str = "unspecified",
    component_id: str = "unspecified",
    unit: str | None = None,
) -> dict[str, Any]:
    if min_samples < 3:
        raise InputValidationError("min_samples must be at least 3 for a trend", stage="trend")
    if method not in ("theil_sen", "linear"):
        raise InputValidationError("trend method must be theil_sen or linear", stage="trend")
    if len(observations) < min_samples:
        return {
            "record_type": "ConditionTrendEstimate",
            "estimate_id": f"{asset_id}:{component_id}:{condition_variable}",
            "asset_id": asset_id,
            "component_id": component_id,
            "condition_variable": condition_variable,
            "status": "insufficient_samples",
            "sample_count": len(observations),
            "minimum_samples": min_samples,
            "unit": unit,
            "measurement_history": list(observations),
            "time_range": None,
            "method": method,
            "slope_per_day": None,
            "confidence_interval": None,
            "uncertainty_band": None,
            "assumptions": ["at_least_minimum_registered_time_separated_observations"],
            "quality_gates": {"minimum_sample_gate_met": False, "comparable_units": True, "human_review_required": True},
            "warnings": ["insufficient_samples_for_trend"],
            "human_review_required": True,
            "decision_support_only": True,
            "non_claims": list(CONDITION_PHRASES),
            "forecast": False,
        }
    times: list[float] = []
    values: list[float] = []
    units: set[str] = set()
    warnings: list[str] = []
    cameras: set[str] = set()
    materials: set[str] = set()
    lighting: set[str] = set()
    for observation in observations:
        if "value" not in observation:
            raise InputValidationError("observation requires value", stage="trend")
        value = float(observation["value"])
        if not math.isfinite(value):
            raise InputValidationError("observation value must be finite", stage="trend")
        times.append(_parse_day(observation))
        values.append(value)
        if "unit" in observation:
            units.add(str(observation["unit"]))
        if "camera_id" in observation:
            cameras.add(str(observation["camera_id"]))
        if "material" in observation:
            materials.add(str(observation["material"]))
        if "lighting" in observation:
            lighting.add(str(observation["lighting"]))
    declared_unit = unit or (next(iter(units)) if len(units) == 1 else None)
    if len(units) > 1:
        return {
            "record_type": "ConditionTrendEstimate",
            "estimate_id": f"{asset_id}:{component_id}:{condition_variable}",
            "asset_id": asset_id,
            "component_id": component_id,
            "condition_variable": condition_variable,
            "status": "incomparable_capture_conditions",
            "sample_count": len(observations),
            "minimum_samples": min_samples,
            "unit": declared_unit,
            "measurement_history": list(observations),
            "time_range": None,
            "method": method,
            "slope_per_day": None,
            "confidence_interval": None,
            "uncertainty_band": None,
            "assumptions": ["consistent_measurement_units"],
            "quality_gates": {"minimum_sample_gate_met": True, "comparable_units": False, "human_review_required": True},
            "warnings": ["incomparable_units"],
            "human_review_required": True,
            "decision_support_only": True,
            "non_claims": list(CONDITION_PHRASES),
            "forecast": False,
        }
    if len(cameras) > 1:
        warnings.append("camera_changed_between_observations")
    if len(materials) > 1:
        warnings.append("material_changed_between_observations")
    if len(lighting) > 1:
        warnings.append("lighting_changed_between_observations")
    time_array = np.asarray(times, dtype=np.float64)
    value_array = np.asarray(values, dtype=np.float64)
    order = np.argsort(time_array)
    time_array = time_array[order]
    value_array = value_array[order]
    time_separated = bool(np.unique(time_array).size >= min_samples)
    if not time_separated:
        warnings.append("observations_not_time_separated")
    try:
        if method == "theil_sen":
            slope, intercept, interval = _theil_sen(time_array, value_array)
            standard_error = (interval[1] - interval[0]) / (2.0 * 1.96)
        else:
            slope, intercept, interval, standard_error = _linear_ols(time_array, value_array)
    except InputValidationError:
        return {
            "record_type": "ConditionTrendEstimate",
            "estimate_id": f"{asset_id}:{component_id}:{condition_variable}",
            "asset_id": asset_id,
            "component_id": component_id,
            "condition_variable": condition_variable,
            "status": "incomparable_capture_conditions",
            "sample_count": len(observations),
            "minimum_samples": min_samples,
            "unit": declared_unit,
            "measurement_history": list(observations),
            "time_range": None,
            "method": method,
            "slope_per_day": None,
            "confidence_interval": None,
            "uncertainty_band": None,
            "assumptions": ["distinct_observation_times"],
            "quality_gates": {"minimum_sample_gate_met": True, "comparable_units": True, "time_separated": False, "human_review_required": True},
            "warnings": ["observations_not_time_separated"],
            "human_review_required": True,
            "decision_support_only": True,
            "non_claims": list(CONDITION_PHRASES),
            "forecast": False,
        }
    unit_label = f"{declared_unit}/day" if declared_unit else "value_unit/day"
    width = max(0.0, interval[1] - interval[0])
    return {
        "record_type": "ConditionTrendEstimate",
        "estimate_id": f"{asset_id}:{component_id}:{condition_variable}",
        "asset_id": asset_id,
        "component_id": component_id,
        "condition_variable": condition_variable,
        "status": "estimated",
        "sample_count": len(observations),
        "minimum_samples": min_samples,
        "unit": declared_unit,
        "slope_units": unit_label,
        "time_range": {"start_day": round(float(time_array.min()), 6), "end_day": round(float(time_array.max()), 6), "span_days": round(float(time_array.max() - time_array.min()), 6)},
        "measurement_history": list(observations),
        "method": method,
        "slope_per_day": round(slope, 10),
        "intercept": round(intercept, 10),
        "confidence_interval": [round(interval[0], 10), round(interval[1], 10)],
        "uncertainty_band": {"type": "slope_confidence_interval", "confidence_level": 0.95, "width": round(width, 10), "slope_standard_error_approx": round(standard_error, 10)},
        "assumptions": [
            "observations_are_registered_to_the_same_fixed_asset",
            "capture_conditions_comparable_or_flagged",
            "linear_trend_is_an_approximation_not_a_physical_law",
        ],
        "quality_gates": {
            "minimum_sample_gate_met": len(observations) >= min_samples,
            "comparable_units": True,
            "time_separated": time_separated,
            "camera_consistent": len(cameras) <= 1,
            "material_consistent": len(materials) <= 1,
            "lighting_consistent": len(lighting) <= 1,
            "human_review_required": True,
        },
        "warnings": warnings,
        "human_review_required": True,
        "decision_support_only": True,
        "non_claims": list(CONDITION_PHRASES),
        "forecast": False,
        "not_for": ["moving_entity_trajectory", "maintenance_certification", "structural_safety_determination"],
    }
