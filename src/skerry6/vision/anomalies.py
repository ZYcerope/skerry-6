from __future__ import annotations

from typing import Any

import numpy as np

from skerry6.vision.segmentation import SegmentationMask, connected_components


def extract_anomaly_regions(mask: SegmentationMask, min_area_pixels: int = 12, max_regions: int = 64) -> list[dict[str, Any]]:
    if min_area_pixels <= 0:
        raise ValueError("min_area_pixels must be positive")
    if max_regions <= 0:
        raise ValueError("max_regions must be positive")
    binary = mask.binary()
    labels, count = connected_components(binary)
    regions: list[dict[str, Any]] = []
    for component in range(1, count + 1):
        component_mask = labels == component
        area = int(np.count_nonzero(component_mask))
        if area < min_area_pixels:
            continue
        ys, xs = np.nonzero(component_mask)
        confidence = float(np.mean(mask.probability[component_mask]))
        candidate_label = mask.label if mask.label.endswith("_candidate") else f"{mask.label}_candidate"
        regions.append(
            {
                "component": component,
                "label": candidate_label,
                "candidate_class": mask.label,
                "anomaly_score": round(confidence, 6),
                "area_pixels": area,
                "bbox_xyxy": [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1],
                "human_review_status": "pending_review",
                "claim_scope": "visual_indicator_only",
            }
        )
    regions.sort(key=lambda r: (-r["area_pixels"], r["bbox_xyxy"][1], r["bbox_xyxy"][0]))
    return regions[:max_regions]


def anomaly_summary(regions: list[dict[str, Any]]) -> dict[str, Any]:
    if not regions:
        return {
            "candidate_count": 0,
            "total_area_pixels": 0,
            "max_anomaly_score": 0.0,
            "human_review_status": "not_required",
            "interpretation": "no_candidate_region_above_threshold",
        }
    return {
        "candidate_count": len(regions),
        "total_area_pixels": int(sum(r["area_pixels"] for r in regions)),
        "max_anomaly_score": round(max(float(r["anomaly_score"]) for r in regions), 6),
        "human_review_status": "pending_review",
        "interpretation": "candidate_visible_anomaly_requires_human_review",
    }
