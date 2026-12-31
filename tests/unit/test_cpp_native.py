from __future__ import annotations

import os
import random
import subprocess
import sys

import numpy as np
import pytest

from skerry6.geometry.spatialindex import BruteForceBoxIndex, GridBoxIndex
from skerry6.runtime import cppbridge
from skerry6.tracking.tracker import MultiObjectTracker, TrackerConfig
from skerry6.utils.errors import InputValidationError, ResourceLimitError
from skerry6.vision.detection import Detection
from skerry6.vision.segmentation import component_stats


def _require_cpp() -> None:
    if not cppbridge.cpp_available():
        pytest.skip("C++ engine is not built in this environment")


def _boxes(seed: int, count: int) -> list[tuple[int, tuple[float, float, float, float]]]:
    rng = random.Random(seed)
    items = []
    for item_id in range(count):
        x = rng.uniform(-40.0, 180.0)
        y = rng.uniform(-40.0, 180.0)
        width = rng.uniform(0.5, 30.0)
        height = rng.uniform(0.5, 30.0)
        items.append((item_id, (x, y, x + width, y + height)))
    return items


def _detection(x: float, y: float, *, class_id: int = 0) -> Detection:
    return Detection(class_id=class_id, label=f"class_{class_id}", confidence=0.9, box=(x, y, x + 12.0, y + 12.0))


def test_cpp_engine_builds_with_expected_version_and_iou():
    _require_cpp()
    assert cppbridge.cpp_version() == "0.2.25"
    assert cppbridge.cpp_box_iou((0.0, 0.0, 10.0, 10.0), (0.0, 0.0, 10.0, 10.0)) == pytest.approx(1.0)
    assert cppbridge.cpp_box_iou((0.0, 0.0, 10.0, 10.0), (20.0, 20.0, 30.0, 30.0)) == pytest.approx(0.0)
    assert cppbridge.cpp_box_iou((0.0, 0.0, 10.0, 10.0), (5.0, 0.0, 15.0, 10.0)) == pytest.approx(1.0 / 3.0)


def test_cpp_grid_index_matches_python_and_brute_force():
    _require_cpp()
    items = _boxes(23, 160)
    native = GridBoxIndex(cell_size=16.0)
    python_index = GridBoxIndex(cell_size=16.0, prefer_native=False)
    brute = BruteForceBoxIndex()
    assert native.backend == "cpp"
    assert python_index.backend == "python"
    for item_id, box in items:
        native.add(item_id, box)
        python_index.add(item_id, box)
        brute.add(item_id, box)
    rng = random.Random(29)
    for _ in range(80):
        x = rng.uniform(-50.0, 220.0)
        y = rng.uniform(-50.0, 220.0)
        query = (x, y, x + rng.uniform(0.5, 45.0), y + rng.uniform(0.5, 45.0))
        for expansion in (0.0, 3.0):
            expected = brute.query(query, expansion=expansion)
            assert native.query(query, expansion=expansion) == expected
            assert python_index.query(query, expansion=expansion) == expected
    for item_id in (0, 5, 77, 159):
        native.remove(item_id)
        python_index.remove(item_id)
        brute.remove(item_id)
    assert len(native) == len(python_index) == len(brute) == 156
    assert native.stats()["backend"] == "cpp"
    assert python_index.stats()["backend"] == "python"
    with pytest.raises(InputValidationError):
        native.add(0, (0.0, 0.0, 1.0, 1.0))
        native.add(0, (0.0, 0.0, 1.0, 1.0))
    with pytest.raises(KeyError):
        native.remove(9999)


def test_cpp_component_stats_handles_mask_without_components():
    _require_cpp()
    stats, scores = component_stats(np.zeros((4, 4), dtype=bool))
    assert stats == []
    assert scores == []


def test_cpp_grid_index_cell_budget_maps_to_resource_limit():
    _require_cpp()
    native = GridBoxIndex(cell_size=1.0, max_query_cells=4)
    with pytest.raises(ResourceLimitError):
        native.add(1, (0.0, 0.0, 10.0, 10.0))
    assert len(native) == 0


def test_native_grid_tracker_matches_python_grid_and_brute_force():
    _require_cpp()
    snapshots: dict[str, list[dict[str, object]]] = {}
    for backend in ("native", "grid", "brute"):
        tracker = MultiObjectTracker(TrackerConfig(iou_threshold=0.3, min_hits=2, max_misses=1, index_backend=backend))
        for frame in range(8):
            detections = [
                _detection(10.0 + frame * 5.0, 20.0, class_id=0),
                _detection(120.0 - frame * 3.0, 80.0 + frame, class_id=1),
                _detection(260.0, 160.0, class_id=0),
            ]
            tracker.update(detections, frame * 100_000_000)
        if backend == "native":
            assert tracker.active_backend == "cpp"
        else:
            assert tracker.active_backend == "python"
        snapshots[backend] = tracker.snapshot()
    assert snapshots["native"] == snapshots["grid"] == snapshots["brute"]
    assert sorted(track["track_id"] for track in snapshots["native"]) == [1, 2, 3]
    assert all(track["hits"] == 8 for track in snapshots["native"])


def test_native_tracker_handles_zero_threshold_without_missing_candidates():
    _require_cpp()
    tracker = MultiObjectTracker(TrackerConfig(iou_threshold=0.0, min_hits=1, index_backend="native"))
    tracks = tracker.update([_detection(0.0, 0.0)], 0)
    assert tracks[0].track_id == 1
    tracks = tracker.update([_detection(400.0, 400.0)], 100_000_000)
    assert len(tracks) == 1
    assert tracks[0].track_id == 1


def test_forced_python_fallback_does_not_require_cpp_library():
    code = (
        "from skerry6.runtime import cppbridge; "
        "from skerry6.geometry.spatialindex import GridBoxIndex; "
        "from skerry6.tracking.tracker import MultiObjectTracker, TrackerConfig; "
        "from skerry6.vision.detection import Detection; "
        "assert cppbridge.cpp_available() is False; "
        "index = GridBoxIndex(cell_size=16.0); "
        "index.add(1, (0.0, 0.0, 10.0, 10.0)); "
        "assert index.backend == 'python' and index.query((5.0, 5.0, 15.0, 15.0)) == [1]; "
        "tracker = MultiObjectTracker(TrackerConfig(index_backend='native', min_hits=1)); "
        "detection = Detection(0, 'x', 0.9, (0.0, 0.0, 10.0, 10.0)); "
        "tracker.update([detection], 0); "
        "assert tracker.active_backend == 'python'; "
        "print('fallback_ok')"
    )
    env = dict(os.environ)
    env["SKERRY6_FORCE_PYTHON"] = "1"
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False, env=env)
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "fallback_ok"
