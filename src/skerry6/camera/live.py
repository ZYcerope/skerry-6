from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from skerry6.config.settings import InspectionConfig
from skerry6.evidence.export import atomic_write_json
from skerry6.io.videoinput import decode_frames
from skerry6.pipeline.runner import _tracking_detections, inspect_image
from skerry6.tracking.tracker import MultiObjectTracker, TrackerConfig
from skerry6.utils.errors import SkerryError
from skerry6.vision.live import color_for_class, overlay_detections


def _save_image(image: np.ndarray, path: Path) -> None:
    Image.fromarray(np.asarray(image, dtype=np.uint8), mode="RGB").save(path, format="PNG")


def run_live_camera(
    source: str | Path,
    output_dir: str | Path,
    *,
    config: InspectionConfig | None = None,
    max_frames: int = 25,
    stride: int = 1,
    fps: float = 30.0,
    prediction_steps: int = 3,
    tracker_config: TrackerConfig | None = None,
) -> dict[str, Any]:
    cfg = config or InspectionConfig(task="object_detection", preset="fast", scan_max_edge=1600)
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    tracker = MultiObjectTracker(tracker_config)
    frame_records: list[dict[str, Any]] = []
    errors: list[dict[str, Any]] = []
    frame_interval = 1.0 / max(float(fps), 1e-6)
    for frame in decode_frames(source, stride=stride, max_frames=max_frames):
        frame_path = output / f".live_frame_{frame.frame_index:06d}.png"
        _save_image(frame.image_rgb, frame_path)
        try:
            result = inspect_image(frame_path, cfg)
            detections = _tracking_detections(result.bundle)
            timestamp_ns = int(round((frame.presentation_time_s if frame.presentation_time_s > 0 else frame.frame_index * frame_interval) * 1e9))
            active_tracks = tracker.update(detections, timestamp_ns)
            boxes: list[dict[str, Any]] = []
            for track in active_tracks:
                class_id = int(track.class_id)
                label = str(track.label)
                color = color_for_class(class_id, label)
                speed_px = float((track.velocity_xy[0] ** 2 + track.velocity_xy[1] ** 2) ** 0.5)
                predictions = track.predicted_trajectory(prediction_steps, frame_interval)
                description = f"{label} {track.confidence:.2f} {speed_px:.1f}px/s"
                if predictions:
                    description += f" pred+{len(predictions)}"
                boxes.append(
                    {
                        "box": [float(v) for v in track.box],
                        "color": [int(v) for v in color],
                        "label": label,
                        "description": description,
                        "predicted_boxes": predictions,
                    }
                )
            annotated, drawn = overlay_detections(frame.image_rgb, boxes, box_width=2)
            annotated_path = output / f"live_frame_{frame.frame_index:06d}.png"
            _save_image(annotated, annotated_path)
            frame_records.append(
                {
                    "frame_index": frame.frame_index,
                    "presentation_time_s": frame.presentation_time_s,
                    "annotated_path": str(annotated_path),
                    "detection_count": len(detections),
                    "track_count": len(active_tracks),
                    "boxes": boxes,
                    "total_ms": result.bundle["processing_timestamps"]["total_ms"],
                }
            )
        except SkerryError as exc:
            frame_records.append({"frame_index": frame.frame_index, "error": exc.to_dict()})
            errors.append(exc.to_dict())
        finally:
            frame_path.unlink(missing_ok=True)
    summary = {
        "source": str(source),
        "frame_count": len(frame_records),
        "frames": frame_records,
        "errors": errors,
        "prediction_steps": prediction_steps,
        "tracker": tracker.describe(),
    }
    atomic_write_json(output / "live_summary.json", summary)
    return summary
