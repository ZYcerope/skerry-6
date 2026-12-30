# Tracking and Association

Version 0.2.25 wires the deterministic tracker into the video pipeline and CLI and uses a compiled C++23 box index with Python fallback.

## MultiObjectTracker

Location: `skerry6.tracking.tracker`.

The tracker keeps a sequence-local `track_id` for each object across frames. It does not assign global identity across separate capture sessions.

| Step | Behavior |
|---|---|
| Motion | Each track stores center velocity in pixels per second. Prediction uses the real timestamp delta capped by `max_extrapolation_s`. `Track.predicted_trajectory(steps=1..5)` returns future boxes. |
| Live overlay | Live camera mode draws one box per track with a class color, speed, and prediction count; colors avoid pink and black. |
| Gating | A track and detection can match only when classes match (if `class_aware`) and IoU between predicted box and detection box is at least `iou_threshold`. |
| Assignment | Candidate pairs are sorted by IoU descending, then track ID ascending, then detection index ascending. The first free pair is assigned. The result is deterministic. |
| Lifecycle | States are `tentative`, `confirmed`, `lost`, `terminated`. A track becomes `confirmed` at `min_hits`. A missed confirmed track becomes `lost`. After more than `max_misses` misses it becomes `terminated` and its ID is never reused. |
| Timestamp | Timestamps are integer nanoseconds and must be monotonic. A regression raises `InputValidationError`. |
| Index backend | `TrackerConfig.index_backend` accepts `native`, `grid`, or `brute`. `native` uses the C++ grid matcher when built, otherwise the Python grid index. `grid` and `brute` force the Python reference paths. |

## Video pipeline and CLI

`inspect_video` runs `inspect_image` for each bounded frame, extracts boxes from `detections` or from `anomalies.regions`, converts frame presentation time to nanoseconds, and updates the tracker. Each frame record gets `tracks` and `track_ids`. The result gets a `tracking` object with the schema label `tracking_summary_v1`, track list, lifecycle counts, active index backend, and configuration. Tracking is enabled by default and also works when no evidence output directory is supplied.

```bash
skerry6 inspect video frames_dir --stride 2 --max-frames 25 --output-dir evidence_dir
skerry6 --json inspect video frames_dir --max-frames 25 --tracker-index native
skerry6 --json inspect video frames_dir --max-frames 25 --no-tracking
```

Python:

```python
from skerry6.pipeline.runner import inspect_video
from skerry6.tracking.tracker import TrackerConfig

result = inspect_video(
    "frames_dir",
    max_frames=25,
    tracker_config=TrackerConfig(iou_threshold=0.3, min_hits=2, max_misses=2),
)
print(result.tracking["total_track_count"], result.frames[0]["track_ids"])
```

## Tracking metrics

Location: `skerry6.evaluation.trackingmetrics`.

`evaluate_tracking` matches predictions to ground truth per frame by IoU and class, then reports true positives, false positives, false negatives, identity switches, MOTA, and IDF1. ID matching uses greedy overlap assignment with deterministic tie breaking. The metric definition is versioned as `tracking_summary_v1`.

## Spatial index and native engine

Location: `skerry6.geometry.spatialindex` and `native/cpp`.

- `BruteForceBoxIndex`: exact candidate query over stored boxes in Python.
- `GridBoxIndex`: uniform grid broad phase with conservative cell coverage and an exact intersection filter. It returns the same candidate set as brute force. A cell budget stops pathological queries with `ResourceLimitError`. It uses the compiled C++ engine when available and the Python grid otherwise.
- C++ engine: `native/cpp/src/boxindex.cpp` implements the grid index, IoU, and deterministic greedy matching; `native/cpp/src/nativecpp.cpp` exports the C ABI; `skerry6.runtime.cppbridge` loads `_nativecpp.so` with ctypes.
- Build: `python scripts/buildcpp.py`. Set `SKERRY6_FORCE_PYTHON=1` to force Python fallback.

Boxes use `xyxy_half_open_pixels`; touching edges do not intersect. `tests/unit/test_cpp_native.py` checks parity between native, Python grid, and brute-force paths.

## Tracker index benchmark

`scripts/benchmarktracker.py` runs the same synthetic frame sequence through `native`, `grid`, and `brute`, checks that the final track snapshots are identical, measures between-run variance, and writes a JSON report under `benchmarks/results/`.

```bash
python scripts/buildcpp.py
python scripts/benchmarktracker.py . 20 60 100 12 5
```

Measured on the container CPU (60 frames, 112 detections per frame, 3 warm-up and 20 timed iterations per run, 5 independent runs): mean per sequence was 40.06 ms for the C++ path (0.67 ms/frame, slowest sequence per-frame average 0.96 ms, run-mean CV 4.18%), 109.36 ms for the Python grid path (CV 4.38%), and 157.00 ms for Python brute force (CV 4.02%). Final snapshots matched across all three backends. These numbers cover only the tracker update loop on synthetic detections and include ctypes overhead. See [docs/performance.md](performance.md).
