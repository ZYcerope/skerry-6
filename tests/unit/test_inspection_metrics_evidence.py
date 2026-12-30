from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from skerry6.config.settings import InspectionConfig
from skerry6.evaluation.changemetrics import (
    registration_quality_metrics,
    repeat_survey_change_metrics,
)
from skerry6.evaluation.defectmetrics import (
    evaluate_defect_segmentation,
    minimum_defect_width_pixels,
    skeleton_continuity,
    thin_defect_width_m,
)
from skerry6.evaluation.latencymetrics import summarize_latency
from skerry6.evidence.validation import (
    assert_evidence_complete,
    validate_evidence_completeness,
    validate_model_provenance,
)
from skerry6.pipeline.runner import inspect_image
from skerry6.processing.tiling import (
    Tile,
    coverage_fraction,
    crop_tile,
    plan_tiles,
    reconstruct_tile_masks,
    tile_mask_to_source,
    tile_record,
    tiles_covering_point,
)
from skerry6.utils.errors import EvidenceError


def test_defect_metrics_pixel_boundary_skeleton_and_width():
    truth = np.zeros((64, 64), dtype=bool)
    truth[10:50, 30:33] = True
    metrics = evaluate_defect_segmentation(truth, truth, ground_sampling_distance_m=0.001)
    assert metrics["dice"] == 1.0
    assert metrics["boundary_f1"] == 1.0
    assert metrics["skeleton_continuity_f1"] == 1.0
    assert metrics["minimum_detectable_width"]["minimum_width_pixels"] == 3
    assert metrics["minimum_detectable_width"]["minimum_width_m"] == pytest.approx(0.003)
    assert minimum_defect_width_pixels(truth) == 3
    assert skeleton_continuity(truth, truth) == 1.0
    empty = np.zeros_like(truth)
    assert minimum_defect_width_pixels(empty) == 0
    assert thin_defect_width_m(truth, None)["status"] == "unavailable"
    background = ~truth
    prediction = np.zeros_like(truth)
    prediction[0:4, 0:4] = True
    clean = evaluate_defect_segmentation(prediction, empty, background=background)
    assert clean["false_positive_rate_on_clean_surface"] > 0.0
    assert clean["false_positive_pixels_on_clean_surface"] == 16


def test_change_and_latency_metrics():
    mask = np.zeros((32, 32), dtype=bool)
    mask[5:15, 5:15] = True
    same = repeat_survey_change_metrics(mask, mask.copy())
    assert same["mask_iou"] == 1.0
    assert same["area_delta_fraction"] == 0.0
    assert same["boundary_f1"] == 1.0
    bigger = mask.copy()
    bigger[5:25, 5:15] = True
    changed = repeat_survey_change_metrics(mask, bigger)
    assert changed["area_delta_fraction"] > 0.0
    assert changed["mask_iou"] < 1.0
    quality = registration_quality_metrics({"status": "registered", "confidence": 0.9, "residual_mean_abs": 2.0, "overlap_fraction": 0.9})
    assert quality["usable"] is True
    missing = registration_quality_metrics(None)
    assert missing["usable"] is False
    assert "registration_missing" in missing["reason_codes"]
    low = registration_quality_metrics({"status": "registered", "confidence": 0.1, "residual_mean_abs": 30.0, "overlap_fraction": 0.2})
    assert low["usable"] is False
    assert "confidence_below_threshold" in low["reason_codes"]
    summary = summarize_latency([10.0, 12.0, 11.0, 20.0], warmup=2, stage_timings=[{"decode": 1.0, "quality": 2.0}, {"decode": 1.5, "quality": 2.5}])
    assert summary["sample_count"] == 4
    assert summary["p50"] <= summary["p90"] <= summary["p95"] <= summary["p99"] <= summary["max"]
    assert summary["stages"]["decode"]["sample_count"] == 2
    assert summary["stages"]["quality"]["p95"] == pytest.approx(2.475)
    with pytest.raises(ValueError):
        summarize_latency([])
    with pytest.raises(ValueError):
        summarize_latency([-1.0])


def test_tiling_records_mask_reconstruction_and_coverage():
    tiles = plan_tiles(1000, 700, 640, 64, 16)
    first = tiles[0]
    record = tile_record(first, 1000, 700, overlap=64)
    assert record["tile_origin_xy"] == [first.x, first.y]
    assert record["crop_size_wh"] == [first.width, first.height]
    assert record["inverse_mapping"]["source_x_offset"] == first.x
    assert record["valid_area"] == "full_tile_within_source"
    assert coverage_fraction(tiles, 1000, 700) == 1.0
    covering = tiles_covering_point((first.x + 5, first.y + 5), tiles)
    assert first in covering
    image = np.zeros((700, 1000, 3), dtype=np.uint8)
    crop = crop_tile(image, first)
    assert crop.shape == (first.height, first.width, 3)
    mask = np.zeros((first.height, first.width), dtype=bool)
    mask[0:10, 0:10] = True
    source_mask = tile_mask_to_source(mask, first, image.shape)
    assert source_mask.shape == (700, 1000)
    assert int(source_mask.sum()) == 100
    reconstructed = reconstruct_tile_masks([(first, mask.astype(np.float32))], (700, 1000), mode="max")
    assert reconstructed.shape == (700, 1000)
    assert float(reconstructed.sum()) == 100.0
    overlapping_mask = np.ones((first.height, first.width), dtype=np.float32) * 2.0
    averaged = reconstruct_tile_masks([(first, np.ones((first.height, first.width), dtype=np.float32)), (tiles[1], np.ones((tiles[1].height, tiles[1].width), dtype=np.float32) * 3.0)], (700, 1000), mode="mean")
    assert averaged.max() <= 3.0
    with pytest.raises(Exception):
        crop_tile(image, Tile(0, 900, 100, 640, 640))
    assert overlapping_mask.shape == (first.height, first.width)


def test_evidence_completeness_on_pipeline_bundle(crack_png: Path):
    bundle = inspect_image(crack_png, InspectionConfig()).bundle
    report = validate_evidence_completeness(bundle)
    assert report["complete"] is True
    assert "missing_model_provenance" not in report["issues"]
    assert bundle["model_provenance"]["architecture"] == "reference_surface_baseline"
    assert assert_evidence_complete(bundle)["complete"] is True
    broken = dict(bundle)
    broken["asset"] = {}
    incomplete = validate_evidence_completeness(broken)
    assert incomplete["complete"] is False
    assert "missing_asset_digest" in incomplete["issues"]
    with pytest.raises(EvidenceError):
        assert_evidence_complete(broken)
    strict = dict(bundle)
    strict["model_provenance"] = None
    assert validate_evidence_completeness(strict, require_provenance=True)["complete"] is False
    geospatial_without_crs = dict(bundle)
    geospatial_without_crs["geospatial"] = {"available": True, "crs": None, "uncertainty": None}
    assert "geospatial_available_without_crs" in validate_evidence_completeness(geospatial_without_crs)["issues"]
    bad_crs = dict(bundle)
    bad_crs["geospatial"] = {**bundle["geospatial"], "crs": "EPSG:4326", "coordinate_units": "metre", "available": True}
    assert any(issue.startswith("crs:") for issue in validate_evidence_completeness(bad_crs)["issues"])
    assert validate_model_provenance({"architecture": "x"})["valid"] is False
