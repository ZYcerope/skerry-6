from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from skerry6.vision.postprocess import iou


@dataclass(frozen=True)
class BoxRecord:
    image_id: str
    class_id: int
    box: tuple[float, float, float, float]
    score: float = 1.0


def _match_image(preds: list[BoxRecord], gts: list[BoxRecord], iou_threshold: float) -> tuple[int, int, int]:
    if not gts:
        return 0, len(preds), 0
    ordered = sorted(preds, key=lambda p: -p.score)
    matched = [False] * len(gts)
    tp = 0
    fp = 0
    for pred in ordered:
        best_index = -1
        best_iou = iou_threshold
        for index, gt in enumerate(gts):
            if matched[index] or gt.class_id != pred.class_id:
                continue
            value = iou(pred.box, gt.box)
            if value >= best_iou:
                best_iou = value
                best_index = index
        if best_index >= 0:
            matched[best_index] = True
            tp += 1
        else:
            fp += 1
    fn = len(gts) - tp
    return tp, fp, fn


def _average_precision(predictions: list[BoxRecord], ground_truth: list[BoxRecord], class_id: int, iou_threshold: float) -> float:
    image_ids = sorted({r.image_id for r in predictions} | {r.image_id for r in ground_truth})
    gts_by_image: dict[str, list[BoxRecord]] = {
        image_id: [g for g in ground_truth if g.image_id == image_id and g.class_id == class_id] for image_id in image_ids
    }
    total_gt = sum(len(items) for items in gts_by_image.values())
    if total_gt == 0:
        return 0.0
    class_preds = sorted([p for p in predictions if p.class_id == class_id], key=lambda p: -p.score)
    if not class_preds:
        return 0.0
    matched = {image_id: [False] * len(items) for image_id, items in gts_by_image.items()}
    tp_flags: list[int] = []
    fp_flags: list[int] = []
    for pred in class_preds:
        candidates = gts_by_image[pred.image_id]
        best_index = -1
        best_iou = iou_threshold
        for index, gt in enumerate(candidates):
            if matched[pred.image_id][index]:
                continue
            value = iou(pred.box, gt.box)
            if value >= best_iou:
                best_iou = value
                best_index = index
        if best_index >= 0:
            matched[pred.image_id][best_index] = True
            tp_flags.append(1)
            fp_flags.append(0)
        else:
            tp_flags.append(0)
            fp_flags.append(1)
    tp_cumulative = np.cumsum(tp_flags)
    fp_cumulative = np.cumsum(fp_flags)
    recall = tp_cumulative / float(total_gt)
    precision = tp_cumulative / np.maximum(tp_cumulative + fp_cumulative, 1e-12)
    recall_points = np.linspace(0.0, 1.0, 101)
    interpolated = []
    for point in recall_points:
        mask = recall >= point
        interpolated.append(float(precision[mask].max()) if np.any(mask) else 0.0)
    return float(np.mean(interpolated))


def evaluate_detection(
    predictions: list[BoxRecord],
    ground_truth: list[BoxRecord],
    *,
    iou_thresholds: tuple[float, ...] = (0.5, 0.75),
    class_ids: list[int] | None = None,
) -> dict[str, Any]:
    image_ids = sorted({record.image_id for record in predictions} | {record.image_id for record in ground_truth})
    classes = sorted(class_ids if class_ids is not None else {r.class_id for r in predictions + ground_truth})
    per_class: dict[str, Any] = {}
    aps: list[float] = []
    for threshold in iou_thresholds:
        for class_id in classes:
            tp_total = 0
            fp_total = 0
            fn_total = 0
            for image_id in image_ids:
                preds = [p for p in predictions if p.image_id == image_id and p.class_id == class_id]
                gts = [g for g in ground_truth if g.image_id == image_id and g.class_id == class_id]
                tp, fp, fn = _match_image(preds, gts, threshold)
                tp_total += tp
                fp_total += fp
                fn_total += fn
            precision = tp_total / (tp_total + fp_total) if (tp_total + fp_total) else 0.0
            recall = tp_total / (tp_total + fn_total) if (tp_total + fn_total) else 0.0
            ap = _average_precision(predictions, ground_truth, class_id, threshold)
            key = f"class_{class_id}@iou{threshold:.2f}"
            per_class[key] = {
                "class_id": class_id,
                "iou_threshold": threshold,
                "true_positive": tp_total,
                "false_positive": fp_total,
                "false_negative": fn_total,
                "precision": round(precision, 6),
                "recall": round(recall, 6),
                "f1": round(2 * precision * recall / (precision + recall), 6) if (precision + recall) else 0.0,
                "ap": round(ap, 6),
            }
            aps.append(ap)
    return {
        "metric": "detection_summary_v1",
        "iou_thresholds": list(iou_thresholds),
        "image_count": len(image_ids),
        "mAP": round(float(np.mean(aps)), 6) if aps else 0.0,
        "per_class": per_class,
    }


def false_positives_per_image(predictions: list[BoxRecord], ground_truth: list[BoxRecord], iou_threshold: float = 0.5) -> float:
    image_ids = sorted({r.image_id for r in predictions} | {r.image_id for r in ground_truth})
    if not image_ids:
        return 0.0
    total_fp = 0
    for image_id in image_ids:
        preds = [p for p in predictions if p.image_id == image_id]
        gts = [g for g in ground_truth if g.image_id == image_id]
        _, fp, _ = _match_image(preds, gts, iou_threshold)
        total_fp += fp
    return round(total_fp / float(len(image_ids)), 6)


def confusion_counts(predictions: list[BoxRecord], ground_truth: list[BoxRecord], iou_threshold: float = 0.5) -> dict[str, dict[str, int]]:
    classes = sorted({r.class_id for r in predictions + ground_truth})
    matrix: dict[str, dict[str, int]] = {str(c): {str(d): 0 for d in classes + [-1]} for c in classes + [-1]}
    image_ids = sorted({r.image_id for r in predictions} | {r.image_id for r in ground_truth})
    for image_id in image_ids:
        preds = sorted([p for p in predictions if p.image_id == image_id], key=lambda p: -p.score)
        gts = [g for g in ground_truth if g.image_id == image_id]
        matched = [False] * len(gts)
        for pred in preds:
            best_index = -1
            best_iou = iou_threshold
            for index, gt in enumerate(gts):
                if matched[index]:
                    continue
                value = iou(pred.box, gt.box)
                if value >= best_iou:
                    best_iou = value
                    best_index = index
            if best_index >= 0:
                matched[best_index] = True
                matrix[str(gts[best_index].class_id)][str(pred.class_id)] += 1
            else:
                matrix["-1"][str(pred.class_id)] += 1
        for index, gt in enumerate(gts):
            if not matched[index]:
                matrix[str(gt.class_id)]["-1"] += 1
    return matrix
