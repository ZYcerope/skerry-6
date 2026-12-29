from __future__ import annotations

from typing import Any

import numpy as np


def expected_calibration_error(confidences: list[float], correct: list[bool], bins: int = 10) -> dict[str, Any]:
    if len(confidences) != len(correct):
        raise ValueError("confidences and correctness labels must have equal length")
    if not confidences:
        return {"ece": 0.0, "bins": [], "sample_count": 0}
    if bins <= 0:
        raise ValueError("bins must be positive")
    conf = np.clip(np.asarray(confidences, dtype=np.float64), 0.0, 1.0)
    hit = np.asarray(correct, dtype=np.float64)
    edges = np.linspace(0.0, 1.0, bins + 1)
    total = float(conf.shape[0])
    ece = 0.0
    reliability: list[dict[str, Any]] = []
    for index in range(bins):
        low, high = edges[index], edges[index + 1]
        if index == bins - 1:
            mask = (conf >= low) & (conf <= high)
        else:
            mask = (conf >= low) & (conf < high)
        count = int(np.count_nonzero(mask))
        if count == 0:
            reliability.append({"low": round(float(low), 4), "high": round(float(high), 4), "count": 0, "confidence": None, "accuracy": None})
            continue
        bin_conf = float(conf[mask].mean())
        bin_acc = float(hit[mask].mean())
        ece += (count / total) * abs(bin_conf - bin_acc)
        reliability.append(
            {
                "low": round(float(low), 4),
                "high": round(float(high), 4),
                "count": count,
                "confidence": round(bin_conf, 6),
                "accuracy": round(bin_acc, 6),
            }
        )
    return {"ece": round(float(ece), 6), "bins": reliability, "sample_count": int(total), "bins_requested": bins}


def selective_risk(confidences: list[float], correct: list[bool], coverage: float) -> dict[str, Any]:
    if not confidences:
        return {"coverage_requested": coverage, "coverage_achieved": 0.0, "risk": None, "threshold": None}
    if not 0.0 < coverage <= 1.0:
        raise ValueError("coverage must be in (0, 1]")
    conf = np.asarray(confidences, dtype=np.float64)
    hit = np.asarray(correct, dtype=bool)
    order = np.argsort(-conf, kind="stable")
    keep = max(1, int(np.ceil(coverage * conf.shape[0])))
    selected = order[:keep]
    threshold = float(conf[selected[-1]])
    risk = float(1.0 - hit[selected].mean())
    return {
        "coverage_requested": coverage,
        "coverage_achieved": round(keep / float(conf.shape[0]), 6),
        "risk": round(risk, 6),
        "threshold": round(threshold, 6),
        "selected_count": int(keep),
    }
