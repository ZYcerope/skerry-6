from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Literal

from skerry6.geometry.spatialindex import BruteForceBoxIndex, GridBoxIndex
from skerry6.runtime import cppbridge
from skerry6.utils.errors import InputValidationError
from skerry6.vision.detection import Detection
from skerry6.vision.postprocess import iou

Box = tuple[float, float, float, float]


@dataclass(frozen=True)
class TrackerConfig:
    iou_threshold: float = 0.3
    min_hits: int = 2
    max_misses: int = 2
    class_aware: bool = True
    max_extrapolation_s: float = 1.0
    index_backend: Literal["native", "grid", "brute"] = "native"
    cell_size: float = 64.0
    max_index_cells: int = 100_000

    def __post_init__(self) -> None:
        if not 0.0 <= self.iou_threshold <= 1.0:
            raise InputValidationError("iou_threshold must be in [0, 1]", stage="tracking")
        if self.min_hits < 1:
            raise InputValidationError("min_hits must be at least 1", stage="tracking")
        if self.max_misses < 0:
            raise InputValidationError("max_misses must not be negative", stage="tracking")
        if self.max_extrapolation_s < 0.0:
            raise InputValidationError("max_extrapolation_s must not be negative", stage="tracking")
        if self.index_backend not in ("native", "grid", "brute"):
            raise InputValidationError("index_backend must be native, grid, or brute", stage="tracking")
        if not math.isfinite(self.cell_size) or self.cell_size <= 0.0:
            raise InputValidationError("cell_size must be positive and finite", stage="tracking")
        if self.max_index_cells < 1:
            raise InputValidationError("max_index_cells must be at least 1", stage="tracking")


@dataclass
class Track:
    track_id: int
    class_id: int
    label: str
    box: Box
    confidence: float
    first_seen_ns: int
    last_seen_ns: int
    hits: int = 1
    misses: int = 0
    status: str = "tentative"
    velocity_xy: tuple[float, float] = (0.0, 0.0)
    history: list[int] = field(default_factory=list)

    def predicted_box(self, dt_s: float) -> Box:
        dx = self.velocity_xy[0] * dt_s
        dy = self.velocity_xy[1] * dt_s
        return (self.box[0] + dx, self.box[1] + dy, self.box[2] + dx, self.box[3] + dy)

    def predicted_trajectory(self, steps: int = 5, frame_interval_s: float = 1.0 / 30.0) -> list[dict[str, Any]]:
        if steps < 1 or frame_interval_s <= 0.0:
            return []
        trajectory: list[dict[str, Any]] = []
        for step in range(1, steps + 1):
            box = self.predicted_box(step * frame_interval_s)
            trajectory.append({"step": step, "frame_interval_s": round(frame_interval_s, 6), "box_xyxy": [round(float(value), 3) for value in box]})
        return trajectory

    def to_dict(self) -> dict[str, Any]:
        return {
            "track_id": self.track_id,
            "class_id": self.class_id,
            "label": self.label,
            "box_xyxy": [round(float(v), 3) for v in self.box],
            "box_convention": "xyxy_half_open_pixels",
            "confidence": round(float(self.confidence), 6),
            "status": self.status,
            "hits": self.hits,
            "misses": self.misses,
            "first_seen_ns": self.first_seen_ns,
            "last_seen_ns": self.last_seen_ns,
            "velocity_px_per_s": [round(float(v), 4) for v in self.velocity_xy],
            "predicted_boxes": self.predicted_trajectory(),
            "history": list(self.history),
        }


class MultiObjectTracker:
    def __init__(self, config: TrackerConfig | None = None) -> None:
        self.config = config or TrackerConfig()
        self._tracks: dict[int, Track] = {}
        self._next_id = 1
        self._last_timestamp_ns: int | None = None
        self._last_backend = "cpp" if self.config.index_backend == "native" and cppbridge.cpp_available() else "python"
        self._last_candidate_count = 0

    def _class_compatible(self, track: Track, detection: Detection) -> bool:
        return not self.config.class_aware or track.class_id == detection.class_id

    @property
    def active_backend(self) -> str:
        return self._last_backend

    def describe(self) -> dict[str, Any]:
        return {
            "index_backend": self._last_backend,
            "requested_index_backend": self.config.index_backend,
            "cpp_available": cppbridge.cpp_available(),
            "last_candidate_count": self._last_candidate_count,
            "cell_size": self.config.cell_size,
            "max_index_cells": self.config.max_index_cells,
        }

    def _greedy(self, candidates: list[tuple[float, int, int]]) -> list[tuple[int, int]]:
        candidates.sort()
        matched_tracks: set[int] = set()
        matched_detections: set[int] = set()
        pairs: list[tuple[int, int]] = []
        for _, track_id, det_index in candidates:
            if track_id in matched_tracks or det_index in matched_detections:
                continue
            matched_tracks.add(track_id)
            matched_detections.add(det_index)
            pairs.append((track_id, det_index))
        return pairs

    def _assign_python(self, active: list[Track], detections: list[Detection], dt_s: float, backend: Literal["grid", "brute"]) -> list[tuple[int, int]]:
        if backend == "brute":
            index: BruteForceBoxIndex = BruteForceBoxIndex()
        else:
            index = GridBoxIndex(self.config.cell_size, max_query_cells=self.config.max_index_cells, prefer_native=False)
        predicted = {track.track_id: track.predicted_box(dt_s) for track in active}
        for track in active:
            index.add(track.track_id, predicted[track.track_id])
        candidates: list[tuple[float, int, int]] = []
        for det_index, detection in enumerate(detections):
            if self.config.iou_threshold <= 0.0:
                candidate_ids = [track.track_id for track in active]
            else:
                candidate_ids = index.query(detection.box)
            for track_id in candidate_ids:
                track = self._tracks[track_id]
                if not self._class_compatible(track, detection):
                    continue
                overlap = iou(predicted[track_id], detection.box)
                if overlap >= self.config.iou_threshold:
                    candidates.append((-overlap, track_id, det_index))
        self._last_candidate_count = len(candidates)
        self._last_backend = "python"
        return self._greedy(candidates)

    def _assign(self, active: list[Track], detections: list[Detection], dt_s: float) -> list[tuple[int, int]]:
        if self.config.index_backend == "brute":
            return self._assign_python(active, detections, dt_s, "brute")
        if self.config.index_backend == "grid":
            return self._assign_python(active, detections, dt_s, "grid")
        if cppbridge.cpp_available():
            predicted = [track.predicted_box(dt_s) for track in active]
            try:
                matches = cppbridge.greedy_assign(
                    [track.track_id for track in active],
                    predicted,
                    [track.class_id for track in active],
                    [detection.class_id for detection in detections],
                    [detection.box for detection in detections],
                    self.config.class_aware,
                    self.config.iou_threshold,
                    self.config.cell_size,
                    self.config.max_index_cells,
                )
            except RuntimeError:
                return self._assign_python(active, detections, dt_s, "grid")
            if matches is None:
                return self._assign_python(active, detections, dt_s, "grid")
            self._last_candidate_count = len(matches)
            self._last_backend = "cpp"
            return [(track_id, det_index) for track_id, det_index, _ in matches]
        return self._assign_python(active, detections, dt_s, "grid")

    def update(self, detections: list[Detection], timestamp_ns: int) -> list[Track]:
        if timestamp_ns < 0:
            raise InputValidationError("timestamp_ns must not be negative", stage="tracking")
        if self._last_timestamp_ns is not None and timestamp_ns < self._last_timestamp_ns:
            raise InputValidationError("timestamp_ns must be monotonic", stage="tracking")
        dt_s = 0.0
        if self._last_timestamp_ns is not None:
            dt_s = (timestamp_ns - self._last_timestamp_ns) / 1e9
        self._last_timestamp_ns = timestamp_ns
        step_s = min(dt_s, self.config.max_extrapolation_s)
        active = [track for track in self._tracks.values() if track.status != "terminated"]
        pairs = self._assign(active, detections, step_s)
        matched_map = {track_id: det_index for track_id, det_index in pairs}
        matched_detections = set(matched_map.values())
        for track in active:
            if track.track_id in matched_map:
                detection = detections[matched_map[track.track_id]]
                old_box = track.box
                old_cx = (old_box[0] + old_box[2]) / 2.0
                old_cy = (old_box[1] + old_box[3]) / 2.0
                new_cx = (detection.box[0] + detection.box[2]) / 2.0
                new_cy = (detection.box[1] + detection.box[3]) / 2.0
                if step_s > 0.0:
                    track.velocity_xy = ((new_cx - old_cx) / step_s, (new_cy - old_cy) / step_s)
                track.box = detection.box
                track.confidence = detection.confidence
                track.label = detection.label
                track.last_seen_ns = timestamp_ns
                track.hits += 1
                track.misses = 0
                track.history.append(timestamp_ns)
                if track.status == "lost" or (track.status == "tentative" and track.hits >= self.config.min_hits):
                    track.status = "confirmed" if track.hits >= self.config.min_hits else "tentative"
            else:
                track.misses += 1
                if track.misses > self.config.max_misses:
                    track.status = "terminated"
                elif track.hits >= self.config.min_hits:
                    track.status = "lost"
        for det_index, detection in enumerate(detections):
            if det_index in matched_detections:
                continue
            track = Track(
                track_id=self._next_id,
                class_id=detection.class_id,
                label=detection.label,
                box=detection.box,
                confidence=detection.confidence,
                first_seen_ns=timestamp_ns,
                last_seen_ns=timestamp_ns,
                hits=1,
                misses=0,
                status="confirmed" if self.config.min_hits <= 1 else "tentative",
                history=[timestamp_ns],
            )
            self._next_id += 1
            self._tracks[track.track_id] = track
        return [track for track in self._tracks.values() if track.status != "terminated"]

    def tracks(self) -> list[Track]:
        return list(self._tracks.values())

    def snapshot(self) -> list[dict[str, Any]]:
        return [track.to_dict() for track in self._tracks.values() if track.status != "terminated"]
