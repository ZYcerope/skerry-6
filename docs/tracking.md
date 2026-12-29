# Tracking and Association

Version 0.2.20 adds a deterministic CPU tracker and a spatial candidate index. Both are optional library APIs; the single-image pipeline does not change.

## MultiObjectTracker

Location: `skerry6.tracking.tracker`.

The tracker keeps a sequence-local `track_id` for each object across frames. It does not assign global identity across separate capture sessions.

| Step | Behavior |
|---|---|
| Motion | Each track stores center velocity in pixels per second. Prediction uses the real timestamp delta capped by `max_extrapolation_s`. |
| Gating | A track and detection can match only when classes match (if `class_aware`) and IoU between predicted box and detection box is at least `iou_threshold`. |
| Assignment | Candidate pairs are sorted by IoU descending, then track ID ascending, then detection index ascending. The first free pair is assigned. The result is deterministic. |
| Lifecycle | States are `tentative`, `confirmed`, `lost`, `terminated`. A track becomes `confirmed` at `min_hits`. A missed confirmed track becomes `lost`. After more than `max_misses` misses it becomes `terminated` and its ID is never reused. |
| Timestamp | Timestamps are integer nanoseconds and must be monotonic. A regression raises `InputValidationError`. |

## Tracking metrics

Location: `skerry6.evaluation.trackingmetrics`.

`evaluate_tracking` matches predictions to ground truth per frame by IoU and class, then reports true positives, false positives, false negatives, identity switches, MOTA, and IDF1. ID matching uses greedy overlap assignment with deterministic tie breaking. The metric definition is versioned as `tracking_summary_v1`.

## Spatial index

Location: `skerry6.geometry.spatialindex`.

- `BruteForceBoxIndex`: exact candidate query over stored boxes.
- `GridBoxIndex`: uniform grid broad phase with conservative cell coverage and an exact intersection filter. It returns the same candidate set as brute force. A cell budget stops pathological queries with `ResourceLimitError`.

Boxes use `xyxy_half_open_pixels`; touching edges do not intersect.
