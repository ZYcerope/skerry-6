from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from skerry6.utils.errors import InputValidationError
from skerry6.vision.postprocess import iou

Box = tuple[float, float, float, float]


@dataclass(frozen=True)
class TrackObservation:
    frame_id: str
    track_id: int
    box: Box
    class_id: int = 0


def _group(observations: list[TrackObservation]) -> dict[str, list[TrackObservation]]:
    grouped: dict[str, list[TrackObservation]] = {}
    seen: set[tuple[str, int]] = set()
    for obs in observations:
        key = (obs.frame_id, obs.track_id)
        if key in seen:
            raise InputValidationError("duplicate track observation in one frame", stage="tracking_metrics")
        seen.add(key)
        grouped.setdefault(obs.frame_id, []).append(obs)
    return grouped


def evaluate_tracking(predictions: list[TrackObservation], ground_truth: list[TrackObservation], *, iou_threshold: float = 0.5) -> dict[str, Any]:
    if not 0.0 <= iou_threshold <= 1.0:
        raise InputValidationError("iou_threshold must be in [0, 1]", stage="tracking_metrics")
    pred_by_frame = _group(predictions)
    gt_by_frame = _group(ground_truth)
    frame_ids = sorted(set(pred_by_frame) | set(gt_by_frame))
    matches: dict[str, dict[int, int]] = {}
    true_positive = 0
    false_positive = 0
    false_negative = 0
    for frame_id in frame_ids:
        preds = sorted(pred_by_frame.get(frame_id, []), key=lambda o: o.track_id)
        gts = sorted(gt_by_frame.get(frame_id, []), key=lambda o: o.track_id)
        candidates: list[tuple[float, int, int]] = []
        for pred in preds:
            for gt in gts:
                if pred.class_id != gt.class_id:
                    continue
                overlap = iou(pred.box, gt.box)
                if overlap >= iou_threshold:
                    candidates.append((-overlap, gt.track_id, pred.track_id))
        candidates.sort()
        used_gt: set[int] = set()
        used_pred: set[int] = set()
        frame_matches: dict[int, int] = {}
        for _, gt_id, pred_id in candidates:
            if gt_id in used_gt or pred_id in used_pred:
                continue
            used_gt.add(gt_id)
            used_pred.add(pred_id)
            frame_matches[gt_id] = pred_id
        matches[frame_id] = frame_matches
        true_positive += len(frame_matches)
        false_negative += len(gts) - len(frame_matches)
        false_positive += len(preds) - len(frame_matches)
    identity_switches = 0
    gt_to_pred: dict[int, int] = {}
    for frame_id in frame_ids:
        for gt_id, pred_id in matches[frame_id].items():
            previous = gt_to_pred.get(gt_id)
            if previous is not None and previous != pred_id:
                identity_switches += 1
            gt_to_pred[gt_id] = pred_id
    overlap_counts: dict[tuple[int, int], int] = {}
    for frame_id in frame_ids:
        for gt_id, pred_id in matches[frame_id].items():
            overlap_counts[(gt_id, pred_id)] = overlap_counts.get((gt_id, pred_id), 0) + 1
    ranked = sorted(overlap_counts.items(), key=lambda item: (-item[1], item[0][0], item[0][1]))
    assigned_gt: set[int] = set()
    assigned_pred: set[int] = set()
    idtp = 0
    for (gt_id, pred_id), count in ranked:
        if gt_id in assigned_gt or pred_id in assigned_pred:
            continue
        assigned_gt.add(gt_id)
        assigned_pred.add(pred_id)
        idtp += count
    total_gt = len(ground_truth)
    total_pred = len(predictions)
    mota = 0.0 if total_gt == 0 else 1.0 - (false_positive + false_negative + identity_switches) / float(total_gt)
    idf1 = 0.0 if (total_gt + total_pred) == 0 else 2.0 * idtp / float(total_gt + total_pred)
    return {
        "metric": "tracking_summary_v1",
        "iou_threshold": iou_threshold,
        "frame_count": len(frame_ids),
        "ground_truth_observations": total_gt,
        "prediction_observations": total_pred,
        "true_positive": true_positive,
        "false_positive": false_positive,
        "false_negative": false_negative,
        "id_switch_count": identity_switches,
        "id_true_positive": idtp,
        "mota": round(float(mota), 6),
        "idf1": round(float(idf1), 6),
    }
