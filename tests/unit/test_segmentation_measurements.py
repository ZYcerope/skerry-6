from __future__ import annotations

import numpy as np
import pytest

from skerry6.utils.errors import InputValidationError
from skerry6.vision.anomalies import anomaly_summary, extract_anomaly_regions
from skerry6.vision.measurements import (
    distance_pixels,
    mask_measurements,
    metric_from_pixels,
    polyline_length_pixels,
)
from skerry6.vision.segmentation import (
    SegmentationMask,
    connected_components,
    decode_rle,
    encode_rle,
    merge_tile_probabilities,
)


def test_rle_roundtrip():
    rng = np.random.default_rng(3)
    mask = rng.random((17, 23)) > 0.6
    encoded = encode_rle(mask)
    assert np.array_equal(decode_rle(encoded), mask)


def test_rle_edge_cases():
    empty = np.zeros((4, 4), dtype=bool)
    full = np.ones((4, 4), dtype=bool)
    assert np.array_equal(decode_rle(encode_rle(empty)), empty)
    assert np.array_equal(decode_rle(encode_rle(full)), full)
    with pytest.raises(InputValidationError):
        decode_rle({"size": [2, 2], "counts": [1, 1], "starts_with": False})
    with pytest.raises(InputValidationError):
        encode_rle(np.zeros((2, 2, 2), dtype=bool))
    with pytest.raises(InputValidationError):
        encode_rle(np.zeros((0, 3), dtype=bool))
    with pytest.raises(InputValidationError):
        decode_rle({"size": [2, 2], "counts": [5, -1], "starts_with": False})
    with pytest.raises(InputValidationError):
        decode_rle({"size": [2, 2], "counts": [], "starts_with": False})


def test_mask_validation():
    with pytest.raises(InputValidationError):
        SegmentationMask(0, "crack_candidate", np.zeros((3, 3, 3), dtype=np.float32))
    with pytest.raises(InputValidationError):
        SegmentationMask(0, "crack_candidate", np.array([[0.5, 1.4]], dtype=np.float32))
    with pytest.raises(InputValidationError):
        SegmentationMask(0, "crack_candidate", np.zeros((3, 3), dtype=np.float32), threshold=2.0)
    with pytest.raises(InputValidationError):
        SegmentationMask(0, "crack_candidate", np.zeros((0, 3), dtype=np.float32))


def test_mask_record_and_area():
    probability = np.zeros((10, 10), dtype=np.float32)
    probability[2:5, 3:7] = 0.9
    mask = SegmentationMask(0, "crack_candidate", probability, threshold=0.5)
    assert mask.area_pixels() == 12
    record = mask.to_record()
    assert record["area_pixels"] == 12
    assert record["label"] == "crack_candidate"
    assert decode_rle(record["rle"]).sum() == 12


def test_connected_components_disconnected_regions():
    mask = np.zeros((8, 8), dtype=bool)
    mask[0:2, 0:2] = True
    mask[5:7, 5:7] = True
    labels, count = connected_components(mask)
    assert count == 2
    assert labels[0, 0] != labels[5, 5]
    assert labels[0, 0] == labels[1, 1]


def test_merge_tile_probabilities_restores_seamless_line():
    height, width = 120, 300
    tile_w, overlap = 160, 40
    probability = np.zeros((height, width), dtype=np.float32)
    probability[10:110, 140:143] = 0.95
    tiles = []
    index = 0
    for x in (0, tile_w - overlap):
        crop = probability[:, x : x + tile_w]
        tiles.append({"index": index, "x": x, "y": 0, "width": tile_w, "height": height, "overlap": overlap, "probability": crop})
        index += 1
    merged = merge_tile_probabilities(tiles, (height, width), blend_overlap=True)
    assert merged.shape == (height, width)
    binary = merged >= 0.5
    labels, count = connected_components(binary)
    assert count == 1
    assert binary[10:110, 140:143].all()
    assert int(binary.sum()) == 300


def test_merge_single_tile_identity():
    probability = np.random.default_rng(0).random((20, 30)).astype(np.float32)
    merged = merge_tile_probabilities([{"index": 0, "x": 0, "y": 0, "overlap": 0, "probability": probability}], (20, 30))
    assert np.allclose(merged, probability)


def test_anomaly_regions_filter_small_components():
    probability = np.zeros((20, 20), dtype=np.float32)
    probability[2:6, 2:4] = 0.9
    probability[10, 10] = 0.8
    mask = SegmentationMask(0, "crack_candidate", probability, 0.5)
    regions = extract_anomaly_regions(mask, min_area_pixels=4)
    assert len(regions) == 1
    assert regions[0]["label"] == "crack_candidate"
    assert regions[0]["area_pixels"] == 8
    assert regions[0]["human_review_status"] == "pending_review"
    assert anomaly_summary(regions)["candidate_count"] == 1


def test_anomaly_summary_empty():
    summary = anomaly_summary([])
    assert summary["candidate_count"] == 0
    assert summary["human_review_status"] == "not_required"


def test_mask_measurements_for_line():
    mask = np.zeros((100, 100), dtype=bool)
    mask[20:80, 50:52] = True
    result = mask_measurements(mask)
    assert result["area_pixels"] == 120
    assert result["bbox_xyxy"] == [50, 20, 52, 80]
    assert result["equivalent_width_pixels"] == pytest.approx(2.0)
    assert result["metric_measurement"] is None


def test_mask_measurements_empty():
    result = mask_measurements(np.zeros((5, 5), dtype=bool))
    assert result["area_pixels"] == 0
    assert result["bbox_xyxy"] is None


def test_polyline_and_distance():
    assert polyline_length_pixels([(0.0, 0.0), (3.0, 4.0)]) == pytest.approx(5.0)
    assert polyline_length_pixels([(0.0, 0.0)]) == 0.0
    assert distance_pixels((0.0, 0.0), (0.0, 10.0)) == pytest.approx(10.0)
    with pytest.raises(InputValidationError):
        polyline_length_pixels([(0.0, 0.0), (float("inf"), 1.0)])


def test_metric_requires_scale_and_provenance():
    unavailable = metric_from_pixels(100.0, None, "mm", None)
    assert unavailable["status"] == "unavailable"
    assert unavailable["reason_code"] == "no_metric_scale_basis"
    assert unavailable["value"] is None
    estimated = metric_from_pixels(100.0, 2.0, "mm", "calibrated_target_scale")
    assert estimated["status"] == "estimated"
    assert estimated["value"] == 50.0
    assert metric_from_pixels(100.0, 2.0, "mm", None)["status"] == "unavailable"
