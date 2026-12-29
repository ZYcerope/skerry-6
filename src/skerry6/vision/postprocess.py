from __future__ import annotations

from typing import Any

import numpy as np

from skerry6.processing.tiling import Tile, map_box_to_source
from skerry6.utils.errors import InputValidationError
from skerry6.vision.detection import Detection


def box_area(box: tuple[float, float, float, float]) -> float:
    return max(0.0, box[2] - box[0]) * max(0.0, box[3] - box[1])


def intersection_area(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    x_min = max(a[0], b[0])
    y_min = max(a[1], b[1])
    x_max = min(a[2], b[2])
    y_max = min(a[3], b[3])
    if x_max <= x_min or y_max <= y_min:
        return 0.0
    return (x_max - x_min) * (y_max - y_min)


def iou(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    inter = intersection_area(a, b)
    if inter <= 0.0:
        return 0.0
    union = box_area(a) + box_area(b) - inter
    if union <= 0.0:
        return 0.0
    return inter / union


def validate_box(box: tuple[float, float, float, float], *, width: int | None = None, height: int | None = None) -> tuple[float, float, float, float]:
    if len(box) != 4:
        raise InputValidationError("box must contain four coordinates", stage="postprocess")
    values = np.asarray(box, dtype=np.float64)
    if not np.all(np.isfinite(values)):
        raise InputValidationError("box coordinates must be finite", stage="postprocess")
    x_min, y_min, x_max, y_max = (float(v) for v in values)
    if x_max <= x_min or y_max <= y_min:
        raise InputValidationError("box coordinates must be ordered", stage="postprocess")
    if width is not None and height is not None and (x_min < 0.0 or y_min < 0.0 or x_max > width or y_max > height):
        raise InputValidationError("box lies outside image bounds", stage="postprocess")
    return (x_min, y_min, x_max, y_max)


def clip_box(box: tuple[float, float, float, float], width: int, height: int) -> tuple[tuple[float, float, float, float], bool]:
    x_min = min(max(box[0], 0.0), float(width))
    y_min = min(max(box[1], 0.0), float(height))
    x_max = min(max(box[2], 0.0), float(width))
    y_max = min(max(box[3], 0.0), float(height))
    clipped = (x_min, y_min, x_max, y_max) != tuple(float(v) for v in box)
    if x_max <= x_min or y_max <= y_min:
        raise InputValidationError("box has no area after clipping", stage="postprocess")
    return (x_min, y_min, x_max, y_max), clipped


def normalize_box(box: tuple[float, float, float, float], width: int, height: int) -> tuple[float, float, float, float]:
    if width <= 0 or height <= 0:
        raise InputValidationError("image dimensions must be positive", stage="postprocess")
    return (
        min(max(box[0] / width, 0.0), 1.0),
        min(max(box[1] / height, 0.0), 1.0),
        min(max(box[2] / width, 0.0), 1.0),
        min(max(box[3] / height, 0.0), 1.0),
    )


def non_max_suppression(detections: list[Detection], iou_threshold: float, class_aware: bool = True) -> list[Detection]:
    if not 0.0 <= iou_threshold <= 1.0:
        raise InputValidationError("iou_threshold must be in [0, 1]", stage="postprocess")
    ordered = sorted(detections, key=lambda d: (-d.confidence, d.class_id, d.box))
    kept: list[Detection] = []
    for candidate in ordered:
        suppressed = False
        for existing in kept:
            if class_aware and existing.class_id != candidate.class_id:
                continue
            if iou(existing.box, candidate.box) > iou_threshold:
                suppressed = True
                break
        if not suppressed:
            kept.append(candidate)
    return kept


def filter_detections(detections: list[Detection], confidence_threshold: float, labels_allow: set[str] | None = None) -> list[Detection]:
    if not 0.0 <= confidence_threshold <= 1.0:
        raise InputValidationError("confidence_threshold must be in [0, 1]", stage="postprocess")
    result = []
    for det in detections:
        if det.confidence < confidence_threshold or (labels_allow is not None and det.label not in labels_allow):
            continue
        result.append(det)
    return result


def restore_tile_detections(detections: list[Detection], tiles: dict[int, Tile], source_width: int, source_height: int, iou_threshold: float) -> list[Detection]:
    restored: list[Detection] = []
    for det in detections:
        if det.tile_index is None or det.tile_index not in tiles:
            raise InputValidationError("detection references an unknown tile", stage="postprocess")
        tile = tiles[det.tile_index]
        mapped = map_box_to_source(det.box, tile, source_width, source_height)
        box, clipped = clip_box(mapped, source_width, source_height)
        restored.append(
            Detection(
                class_id=det.class_id,
                label=det.label,
                confidence=det.confidence,
                box=box,
                clipped=clipped or det.clipped,
                normalized_box=normalize_box(box, source_width, source_height),
                tile_index=tile.index,
                extra=dict(det.extra),
            )
        )
    return non_max_suppression(restored, iou_threshold)


def sort_detections(detections: list[Detection]) -> list[Detection]:
    return sorted(detections, key=lambda d: (d.box[1], d.box[0], d.class_id, -d.confidence))


def detections_payload(detections: list[Detection]) -> list[dict[str, Any]]:
    return [d.to_dict() for d in sort_detections(detections)]
