from __future__ import annotations

import pytest

from skerry6.processing.tiling import Tile
from skerry6.utils.errors import InputValidationError
from skerry6.vision.detection import Detection
from skerry6.vision.postprocess import (
    clip_box,
    detections_payload,
    filter_detections,
    iou,
    non_max_suppression,
    normalize_box,
    restore_tile_detections,
    sort_detections,
    validate_box,
)


def test_detection_requires_valid_confidence_and_box():
    with pytest.raises(InputValidationError):
        Detection(class_id=1, label="x", confidence=1.5, box=(0, 0, 10, 10))
    with pytest.raises(InputValidationError):
        Detection(class_id=1, label="x", confidence=0.5, box=(10, 0, 10, 10))
    with pytest.raises(InputValidationError):
        Detection(class_id=1, label="x", confidence=0.5, box=(0, 0, 10, 10), normalized_box=(0.5, 0.0, 0.4, 1.0))


def test_iou_values():
    a = (0.0, 0.0, 10.0, 10.0)
    assert iou(a, a) == pytest.approx(1.0)
    assert iou(a, (20.0, 20.0, 30.0, 30.0)) == 0.0
    assert iou(a, (0.0, 0.0, 10.0, 5.0)) == pytest.approx(0.5)


def test_validate_box_rejects_non_finite_and_out_of_bounds():
    with pytest.raises(InputValidationError):
        validate_box((0.0, 0.0, float("nan"), 5.0), width=10, height=10)
    with pytest.raises(InputValidationError):
        validate_box((0.0, 0.0, 20.0, 5.0), width=10, height=10)
    with pytest.raises(InputValidationError):
        validate_box((5.0, 5.0, 3.0, 8.0))


def test_clip_box_reports_change():
    box, changed = clip_box((-5.0, -1.0, 12.0, 8.0), 10, 10)
    assert changed is True
    assert box == (0.0, 0.0, 10.0, 8.0)
    with pytest.raises(InputValidationError):
        clip_box((-20.0, -20.0, -5.0, -5.0), 10, 10)


def test_normalize_box():
    assert normalize_box((0.0, 0.0, 50.0, 25.0), 100, 50) == pytest.approx((0.0, 0.0, 0.5, 0.5))
    with pytest.raises(InputValidationError):
        normalize_box((0, 0, 1, 1), 0, 10)


def test_nms_keeps_highest_confidence():
    dets = [
        Detection(0, "a", 0.6, (0.0, 0.0, 10.0, 10.0)),
        Detection(0, "a", 0.9, (1.0, 1.0, 11.0, 11.0)),
        Detection(1, "b", 0.8, (1.0, 1.0, 11.0, 11.0)),
    ]
    kept = non_max_suppression(dets, 0.5, class_aware=True)
    assert len(kept) == 2
    labels = sorted(d.label for d in kept)
    assert labels == ["a", "b"]
    assert max(d.confidence for d in kept if d.label == "a") == 0.9
    with pytest.raises(InputValidationError):
        non_max_suppression(dets, 1.5)


def test_nms_class_agnostic_suppresses_across_classes():
    dets = [Detection(0, "a", 0.9, (0.0, 0.0, 10.0, 10.0)), Detection(1, "b", 0.8, (0.0, 0.0, 10.0, 10.0))]
    assert len(non_max_suppression(dets, 0.5, class_aware=False)) == 1


def test_filter_detections():
    dets = [Detection(0, "a", 0.2, (0, 0, 5, 5)), Detection(1, "b", 0.8, (0, 0, 5, 5))]
    assert len(filter_detections(dets, 0.5)) == 1
    assert len(filter_detections(dets, 0.1, labels_allow={"a"})) == 1
    with pytest.raises(InputValidationError):
        filter_detections(dets, 2.0)


def test_restore_tile_detections_offsets_and_merges():
    tiles = {0: Tile(0, 0, 0, 640, 640), 1: Tile(1, 360, 0, 640, 640)}
    dets = [
        Detection(0, "crack_candidate", 0.8, (250.0, 100.0, 280.0, 130.0), tile_index=1),
        Detection(0, "crack_candidate", 0.7, (610.0, 100.0, 640.0, 130.0), tile_index=0),
    ]
    restored = restore_tile_detections(dets, tiles, 1000, 640, iou_threshold=0.5)
    assert len(restored) == 1
    assert restored[0].box == pytest.approx((610.0, 100.0, 640.0, 130.0))
    assert restored[0].normalized_box is not None


def test_restore_unknown_tile_raises():
    det = Detection(0, "a", 0.8, (0.0, 0.0, 10.0, 10.0), tile_index=9)
    with pytest.raises(InputValidationError):
        restore_tile_detections([det], {}, 100, 100, 0.5)


def test_payload_sorted_deterministically():
    dets = [Detection(0, "b", 0.8, (10.0, 20.0, 30.0, 40.0)), Detection(0, "a", 0.8, (0.0, 0.0, 10.0, 10.0))]
    ordered = sort_detections(dets)
    assert [d.label for d in ordered] == ["a", "b"]
    payload = detections_payload(dets)
    assert payload[0]["box_convention"] == "xyxy_half_open_pixels"
