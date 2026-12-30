from __future__ import annotations

import numpy as np
import pytest

from skerry6.evidence.records import AssetChangeRecord, ConditionTrendEstimate
from skerry6.geospatial.accuracy import image_to_world_accuracy_report, validate_control_points
from skerry6.geospatial.change import CHANGE_CLASSES, compare_repeat_survey
from skerry6.geospatial.crs import crs_metadata, validate_crs_metadata
from skerry6.geospatial.trend import estimate_condition_trend
from skerry6.geospatial.uncertainty import (
    ground_sampling_distance,
    propagate_metric_uncertainty,
    validate_scale_inputs,
)
from skerry6.utils.errors import GeospatialError


def _registered() -> dict[str, object]:
    return {
        "status": "registered",
        "reason_codes": [],
        "transform": {"type": "translation_pixels", "apply_to": "later", "dx": 0, "dy": 0},
        "residual_mean_abs": 1.2,
        "overlap_fraction": 0.95,
        "confidence": 0.9,
        "control_point_count": 6,
        "inlier_ratio": 0.95,
    }


def test_crs_metadata_and_contradiction_checks():
    meta = crs_metadata("EPSG:4326")
    assert meta["kind"] == "geographic"
    assert meta["units"] == "degree"
    assert meta["axis_order"] == "latitude_longitude_authority_order"
    projected = crs_metadata("EPSG:32650")
    assert projected["kind"] == "projected"
    assert projected["axis_order"] == "easting_northing"
    ok = validate_crs_metadata("EPSG:4326", axis_order="lat_lon", units="degree")
    assert ok["valid"] is True
    bad_units = validate_crs_metadata("EPSG:4326", units="metre")
    assert bad_units["valid"] is False
    assert "geographic_crs_declared_in_metres" in bad_units["issues"]
    bad_axis = validate_crs_metadata("EPSG:4326", axis_order="east_north")
    assert "geographic_crs_declared_as_projected_axis_order" in bad_axis["issues"]
    unknown = crs_metadata("EPSG:9999")
    assert unknown["valid"] is False
    assert validate_crs_metadata("EPSG:9999")["valid"] is False
    with pytest.raises(GeospatialError):
        crs_metadata("EPSG:0")


def test_ground_sampling_distance_and_uncertainty():
    gsd = ground_sampling_distance(sensor_pixel_pitch_um=5.0, focal_length_mm=10.0, working_distance_m=2.0)
    assert gsd["valid"] is True
    assert gsd["gsd_m"] == pytest.approx(0.001)
    assert gsd["mm_per_pixel"] == pytest.approx(1.0)
    invalid = ground_sampling_distance(sensor_pixel_pitch_m=None, focal_length_m=None, working_distance_m=None)
    assert invalid["valid"] is False
    assert "invalid_sensor_pixel_pitch" in invalid["reason_codes"]
    propagated = propagate_metric_uncertainty(100.0, gsd_m=0.001, gsd_uncertainty_m=0.0001, pixel_sigma_px=0.5)
    assert propagated["status"] == "estimated"
    assert propagated["value"] == pytest.approx(0.1)
    expected = float(np.hypot(0.001 * 0.5, 100.0 * 0.0001))
    assert propagated["uncertainty"] == pytest.approx(expected)
    unavailable = propagate_metric_uncertainty(100.0, gsd_m=None)
    assert unavailable["status"] == "unavailable"
    assert "invalid_scale_basis" in unavailable["reason_codes"]
    assert validate_scale_inputs(None, None)["valid"] is False
    assert validate_scale_inputs(120.0, "scale_bar_50cm")["valid"] is True


def test_image_to_world_accuracy_classes_and_control_points():
    relative_only = image_to_world_accuracy_report(
        gsd_m=0.001,
        gsd_uncertainty_m=0.0001,
        pixel_sigma_px=0.5,
        control_type="none",
        control_uncertainty_m=0.0,
        crs="EPSG:32650",
    )
    assert relative_only["valid"] is True
    assert relative_only["accuracy_type"] == "relative_accuracy_only"
    assert relative_only["survey_grade_claim"] is False
    consumer = image_to_world_accuracy_report(
        gsd_m=0.001,
        gsd_uncertainty_m=0.0001,
        pixel_sigma_px=0.5,
        control_type="consumer_gnss",
        control_uncertainty_m=5.0,
    )
    assert consumer["accuracy_type"] == "estimated_consumer_grade"
    survey = image_to_world_accuracy_report(
        gsd_m=0.001,
        gsd_uncertainty_m=0.0001,
        pixel_sigma_px=0.5,
        control_type="surveyed_control",
        control_uncertainty_m=0.02,
        control_point_count=6,
        crs="EPSG:32650",
    )
    assert survey["accuracy_type"] == "survey_controlled_estimate"
    assert survey["survey_grade_claim"] is True
    insufficient = image_to_world_accuracy_report(
        gsd_m=0.001,
        gsd_uncertainty_m=0.0001,
        pixel_sigma_px=0.5,
        control_type="rtk_ppk",
        control_uncertainty_m=0.03,
        control_point_count=2,
    )
    assert insufficient["valid"] is False
    assert "insufficient_control_points" in insufficient["reason_codes"]
    points = [
        {"pixel": [10.0, 10.0], "world": [500000.0, 5000000.0], "residual_px": 0.4},
        {"pixel": [600.0, 15.0], "world": [500010.0, 5000001.0], "residual_px": 0.6},
        {"pixel": [300.0, 450.0], "world": [500005.0, 4999990.0], "residual_px": 0.8},
        {"pixel": [595.0, 440.0], "world": [500009.0, 4999991.0], "residual_px": 0.5},
    ]
    report = validate_control_points(points, crs="EPSG:32650")
    assert report["valid"] is True
    assert report["residual_mean_px"] == pytest.approx(0.575)
    clustered = validate_control_points([{"pixel": [10.0, 10.0], "world": [1, 2]}, {"pixel": [10.0, 10.0], "world": [1, 2]}, {"pixel": [10.0, 10.0], "world": [1, 2]}])
    assert clustered["valid"] is False
    assert "control_points_collinear_or_clustered" in clustered["issues"]


def test_repeat_survey_change_classes_and_record_validation():
    assert "not_visible_in_followup" in CHANGE_CLASSES
    assert "comparison_unreliable" in CHANGE_CLASSES
    earlier = np.zeros((64, 64), dtype=bool)
    earlier[10:30, 10:20] = True
    same = compare_repeat_survey(
        earlier,
        earlier.copy(),
        earlier_inspection_id="i1",
        later_inspection_id="i2",
        earlier_observation_id="o1",
        later_observation_id="o2",
        asset_id="asset-1",
        component_id="wall-1",
        registration=_registered(),
        gsd_m=0.001,
        gsd_uncertainty_m=0.0001,
    )
    assert same["comparison_status"] == "previously_observed_candidate"
    assert same["observed_surface_difference"]["mask_iou"] == 1.0
    assert same["area_measurement"]["status"] == "estimated"
    parsed = AssetChangeRecord.model_validate(same)
    assert parsed.record_type == "AssetChangeRecord"
    larger = earlier.copy()
    larger[10:45, 10:20] = True
    increased = compare_repeat_survey(
        earlier,
        larger,
        earlier_inspection_id="i1",
        later_inspection_id="i2",
        earlier_observation_id="o1",
        later_observation_id="o2",
        asset_id="asset-1",
        component_id="wall-1",
        registration=_registered(),
    )
    assert increased["comparison_status"] == "apparent_area_increase"
    empty = np.zeros((64, 64), dtype=bool)
    vanished = compare_repeat_survey(
        earlier,
        empty,
        earlier_inspection_id="i1",
        later_inspection_id="i2",
        earlier_observation_id="o1",
        later_observation_id="o2",
        asset_id="asset-1",
        component_id="wall-1",
        registration=_registered(),
    )
    assert vanished["comparison_status"] == "not_visible_in_followup"
    assert "not a repair claim" in vanished["changes"][0]["note"]
    new_region = np.zeros((64, 64), dtype=bool)
    new_region[40:55, 40:55] = True
    appeared = compare_repeat_survey(
        empty,
        new_region,
        earlier_inspection_id="i1",
        later_inspection_id="i2",
        earlier_observation_id="o1",
        later_observation_id="o2",
        asset_id="asset-1",
        component_id="wall-1",
        registration=_registered(),
    )
    assert appeared["comparison_status"] == "new_visual_candidate"
    unreliable_registration = dict(_registered())
    unreliable_registration["status"] = "registration_uncertain"
    unreliable_registration["reason_codes"] = ["residual_above_threshold"]
    unreliable = compare_repeat_survey(
        earlier,
        earlier.copy(),
        earlier_inspection_id="i1",
        later_inspection_id="i2",
        earlier_observation_id="o1",
        later_observation_id="o2",
        asset_id="asset-1",
        component_id="wall-1",
        registration=unreliable_registration,
    )
    assert unreliable["comparison_status"] == "comparison_unreliable"
    assert unreliable["human_review_status"] == "required"
    shape_mismatch = compare_repeat_survey(
        earlier,
        earlier[:32],
        earlier_inspection_id="i1",
        later_inspection_id="i2",
        earlier_observation_id="o1",
        later_observation_id="o2",
        asset_id="asset-1",
        component_id="wall-1",
        registration=_registered(),
    )
    assert shape_mismatch["comparison_status"] == "comparison_unreliable"


def test_condition_trend_estimation_and_gates():
    observations = [
        {"day": 0, "value": 1.0, "unit": "area_percent", "camera_id": "cam1", "lighting": "diffuse"},
        {"day": 30, "value": 2.0, "unit": "area_percent", "camera_id": "cam1", "lighting": "diffuse"},
        {"day": 60, "value": 3.0, "unit": "area_percent", "camera_id": "cam1", "lighting": "diffuse"},
        {"day": 90, "value": 4.0, "unit": "area_percent", "camera_id": "cam1", "lighting": "diffuse"},
    ]
    estimate = estimate_condition_trend(observations, method="theil_sen", asset_id="asset-1", component_id="wall-1")
    assert estimate["status"] == "estimated"
    assert estimate["slope_per_day"] == pytest.approx(0.0333333333, abs=1e-6)
    assert estimate["confidence_interval"][0] <= estimate["slope_per_day"] <= estimate["confidence_interval"][1]
    assert estimate["human_review_required"] is True
    assert estimate["decision_support_only"] is True
    assert estimate["forecast"] is False
    assert "moving_entity_trajectory" in estimate["not_for"]
    ConditionTrendEstimate.model_validate(estimate)
    linear = estimate_condition_trend(observations, method="linear")
    assert linear["status"] == "estimated"
    assert linear["slope_per_day"] == pytest.approx(0.0333333333, abs=1e-6)
    insufficient = estimate_condition_trend(observations[:2])
    assert insufficient["status"] == "insufficient_samples"
    assert insufficient["human_review_required"] is True
    ConditionTrendEstimate.model_validate(insufficient)
    mixed = [dict(item) for item in observations]
    mixed[2]["unit"] = "area_square_metres"
    incomparable = estimate_condition_trend(mixed)
    assert incomparable["status"] == "incomparable_capture_conditions"
    assert "incomparable_units" in incomparable["warnings"]
    shifted_light = [dict(item) for item in observations]
    shifted_light[3]["lighting"] = "direct_sun"
    warned = estimate_condition_trend(shifted_light)
    assert "lighting_changed_between_observations" in warned["warnings"]
    assert warned["quality_gates"]["lighting_consistent"] is False
