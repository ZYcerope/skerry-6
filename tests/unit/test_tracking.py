from __future__ import annotations

import pytest

from skerry6.evaluation.trackingmetrics import TrackObservation, evaluate_tracking
from skerry6.tracking.tracker import MultiObjectTracker, TrackerConfig
from skerry6.utils.errors import InputValidationError
from skerry6.vision.detection import Detection


def _det(x: float, y: float, *, class_id: int = 0, size: float = 10.0) -> Detection:
    return Detection(
        class_id=class_id,
        label=f"class_{class_id}",
        confidence=0.9,
        box=(x, y, x + size, y + size),
        clipped=False,
        normalized_box=None,
    )


def test_tracker_lifecycle_and_reactivation():
    tracker = MultiObjectTracker(TrackerConfig(iou_threshold=0.3, min_hits=2, max_misses=1, class_aware=True))
    tracks = tracker.update([_det(0.0, 0.0)], 0)
    assert len(tracks) == 1
    assert tracks[0].status == "tentative"
    assert tracks[0].track_id == 1
    tracks = tracker.update([_det(2.0, 0.0)], 100_000_000)
    assert tracks[0].status == "confirmed"
    assert tracks[0].hits == 2
    assert tracks[0].velocity_xy[0] == pytest.approx(20.0)
    tracks = tracker.update([], 200_000_000)
    assert tracks[0].status == "lost"
    assert tracks[0].misses == 1
    tracks = tracker.update([_det(6.0, 0.0)], 300_000_000)
    assert tracks[0].status == "confirmed"
    assert tracks[0].track_id == 1
    tracker.update([], 400_000_000)
    tracks = tracker.update([], 500_000_000)
    assert tracks == []
    assert tracker.tracks()[0].status == "terminated"
    tracks = tracker.update([_det(6.0, 0.0)], 600_000_000)
    assert tracks[0].track_id == 2


def test_tracker_class_awareness_and_snapshot():
    tracker = MultiObjectTracker(TrackerConfig(min_hits=1, class_aware=True))
    tracks = tracker.update([_det(0.0, 0.0, class_id=0), _det(0.0, 0.0, class_id=1)], 0)
    assert sorted(track.class_id for track in tracks) == [0, 1]
    assert all(track.status == "confirmed" for track in tracks)
    payload = tracker.snapshot()
    assert payload[0]["box_convention"] == "xyxy_half_open_pixels"
    assert payload[0]["track_id"] == 1
    looser = MultiObjectTracker(TrackerConfig(min_hits=1, class_aware=False))
    first = looser.update([_det(0.0, 0.0, class_id=0)], 0)
    second = looser.update([_det(0.0, 0.0, class_id=1)], 100_000_000)
    assert second[0].track_id == first[0].track_id


def test_tracker_rejects_regressing_timestamps_and_bad_config():
    tracker = MultiObjectTracker()
    tracker.update([], 100)
    with pytest.raises(InputValidationError):
        tracker.update([], 99)
    with pytest.raises(InputValidationError):
        TrackerConfig(iou_threshold=1.5)
    with pytest.raises(InputValidationError):
        TrackerConfig(min_hits=0)
    with pytest.raises(InputValidationError):
        TrackerConfig(max_misses=-1)


def test_tracking_metrics_perfect_and_identity_switch():
    gt = [TrackObservation("a", 1, (0.0, 0.0, 10.0, 10.0)), TrackObservation("b", 1, (1.0, 0.0, 11.0, 10.0))]
    pred = [TrackObservation("a", 7, (0.0, 0.0, 10.0, 10.0)), TrackObservation("b", 7, (1.0, 0.0, 11.0, 10.0))]
    report = evaluate_tracking(pred, gt)
    assert report["mota"] == pytest.approx(1.0)
    assert report["idf1"] == pytest.approx(1.0)
    assert report["id_switch_count"] == 0
    assert report["true_positive"] == 2
    swapped = [TrackObservation("a", 7, (0.0, 0.0, 10.0, 10.0)), TrackObservation("b", 8, (1.0, 0.0, 11.0, 10.0))]
    report = evaluate_tracking(swapped, gt)
    assert report["id_switch_count"] == 1
    assert report["mota"] == pytest.approx(0.5)
    assert report["idf1"] == pytest.approx(0.5)


def test_tracking_metrics_false_positive_miss_and_validation():
    gt = [TrackObservation("a", 1, (0.0, 0.0, 10.0, 10.0)), TrackObservation("b", 1, (0.0, 0.0, 10.0, 10.0))]
    pred = [TrackObservation("a", 2, (0.0, 0.0, 10.0, 10.0)), TrackObservation("a", 3, (50.0, 50.0, 60.0, 60.0))]
    report = evaluate_tracking(pred, gt)
    assert report["true_positive"] == 1
    assert report["false_positive"] == 1
    assert report["false_negative"] == 1
    assert report["mota"] == pytest.approx(0.0)
    empty = evaluate_tracking([], [])
    assert empty["mota"] == 0.0
    assert empty["idf1"] == 0.0
    with pytest.raises(InputValidationError):
        evaluate_tracking([TrackObservation("a", 1, (0.0, 0.0, 10.0, 10.0)), TrackObservation("a", 1, (1.0, 1.0, 9.0, 9.0))], gt)
    with pytest.raises(InputValidationError):
        evaluate_tracking(pred, gt, iou_threshold=2.0)
