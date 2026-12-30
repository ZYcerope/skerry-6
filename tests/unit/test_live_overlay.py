from __future__ import annotations

import numpy as np

from skerry6.tracking.tracker import MultiObjectTracker, TrackerConfig
from skerry6.vision.detection import Detection
from skerry6.vision.live import color_for_class, overlay_detections


def test_color_for_class_avoids_pink_and_black() -> None:
    for class_id in range(20):
        for label in ("person", "car", "bird", "plane", "leaf", "wind_affected", "surface_region_candidate"):
            color = color_for_class(class_id, label)
            assert all(0 <= channel <= 255 for channel in color)
            assert color != (0, 0, 0)
            assert not (color[0] > 180 and color[1] < 90 and color[2] > 180)


def test_overlay_detections_preserves_shape_and_draws_predictions() -> None:
    image = np.zeros((64, 80, 3), dtype=np.uint8)
    tracker = MultiObjectTracker(TrackerConfig(min_hits=1))
    track = tracker.update([Detection(0, "person", 0.9, (5.0, 6.0, 25.0, 30.0))], 0)[0]
    track.velocity_xy = (12.0, -4.0)
    boxes = [
        {
            "box": [float(v) for v in track.box],
            "color": [52, 111, 173],
            "label": track.label,
            "description": "person 0.90 12.6px/s pred+3",
            "predicted_boxes": track.predicted_trajectory(3, 1.0 / 30.0),
        }
    ]
    annotated, drawn = overlay_detections(image, boxes)
    assert annotated.shape == image.shape
    assert len(drawn) == 1
    assert drawn[0]["description"].startswith("person")
