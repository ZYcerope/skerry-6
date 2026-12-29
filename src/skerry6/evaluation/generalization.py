from __future__ import annotations

from typing import Any

from skerry6.evaluation.segmentationmetrics import evaluate_segmentation


def stratified_segmentation_report(
    samples: list[dict[str, Any]],
    strata_key: str = "site",
) -> dict[str, Any]:
    groups: dict[str, list[dict[str, Any]]] = {}
    for sample in samples:
        for key in ("prediction", "target", strata_key):
            if key not in sample:
                raise ValueError(f"sample misses required field: {key}")
        groups.setdefault(str(sample[strata_key]), []).append(sample)
    report: dict[str, Any] = {"strata_key": strata_key, "strata": {}, "sample_count": len(samples)}
    for name in sorted(groups):
        members = groups[name]
        dice_values = []
        iou_values = []
        for sample in members:
            metrics = evaluate_segmentation(sample["prediction"], sample["target"])
            dice_values.append(metrics["dice"])
            iou_values.append(metrics["iou"])
        report["strata"][name] = {
            "sample_count": len(members),
            "mean_dice": round(sum(dice_values) / len(dice_values), 6),
            "mean_iou": round(sum(iou_values) / len(iou_values), 6),
        }
    return report


def worst_group(report: dict[str, Any], metric: str = "mean_dice") -> dict[str, Any] | None:
    strata = report.get("strata", {})
    if not strata:
        return None
    name = min(strata, key=lambda key: strata[key].get(metric, 1.0))
    return {"stratum": name, **strata[name]}


def domain_gap(report: dict[str, Any], reference: str, metric: str = "mean_dice") -> dict[str, Any]:
    strata = report.get("strata", {})
    if reference not in strata:
        raise ValueError("reference stratum is not present")
    base = float(strata[reference][metric])
    gaps = {name: round(base - float(values[metric]), 6) for name, values in strata.items()}
    return {"reference": reference, "metric": metric, "reference_value": base, "gaps": gaps, "max_gap": max(gaps.values()) if gaps else 0.0}
