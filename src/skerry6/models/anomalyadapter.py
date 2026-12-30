from __future__ import annotations

import importlib
from collections.abc import Callable
from typing import Any

import numpy as np

from skerry6.models.taxonomy import validate_label
from skerry6.processing.color import ensure_rgb
from skerry6.utils.errors import ModelError
from skerry6.vision.segmentation import SegmentationMask

ANOMALIB_METHODS = {
    "efficientad": {"speed_baseline": True, "license_status": "verify_exact_release", "notes": "efficient anomaly baseline"},
    "patchcore": {"speed_baseline": False, "license_status": "verify_exact_release", "notes": "memory-bank anomaly detector"},
    "fastflow": {"speed_baseline": False, "license_status": "verify_exact_release", "notes": "flow-based anomaly detector"},
    "padim": {"speed_baseline": False, "license_status": "verify_exact_release", "notes": "gaussian anomaly detector"},
}


def anomalib_available() -> bool:
    try:
        importlib.import_module("anomalib")
    except Exception:
        return False
    return True


def method_metadata(method: str) -> dict[str, Any]:
    key = method.lower()
    if key not in ANOMALIB_METHODS:
        raise ModelError("anomaly method is not in the evaluated allowlist", stage="anomalyadapter", details={"method": method})
    record = dict(ANOMALIB_METHODS[key])
    record["method"] = key
    record["experimental"] = True
    record["probability_calibrated"] = False
    return record


class ReferenceAnomalyBaseline:
    backend_id = "reference_anomaly_baseline"

    def __init__(self, window: int = 9, sensitivity: float = 3.0) -> None:
        if window < 3 or window % 2 == 0:
            raise ModelError("window must be an odd integer >= 3", stage="anomalyadapter")
        if sensitivity <= 0:
            raise ModelError("sensitivity must be positive", stage="anomalyadapter")
        self.window = window
        self.sensitivity = float(sensitivity)

    @staticmethod
    def _box_mean(gray: np.ndarray, radius: int) -> np.ndarray:
        padded = np.pad(gray, radius, mode="reflect")
        cumulative = np.cumsum(np.cumsum(padded, axis=0), axis=1)
        cumulative = np.pad(cumulative, ((1, 0), (1, 0)), mode="constant")
        height, width = gray.shape
        size = 2 * radius + 1
        y0 = np.arange(height)
        x0 = np.arange(width)
        y1 = y0 + size
        x1 = x0 + size
        total = (
            cumulative[np.ix_(y1, x1)]
            - cumulative[np.ix_(y0, x1)]
            - cumulative[np.ix_(y1, x0)]
            + cumulative[np.ix_(y0, x0)]
        )
        result: np.ndarray = np.asarray(total / float(size * size), dtype=np.float32)
        return result

    def score_map(self, image: np.ndarray) -> np.ndarray:
        rgb = ensure_rgb(image).astype(np.float32)
        if rgb.shape[0] < 3 or rgb.shape[1] < 3:
            return np.zeros(rgb.shape[:2], dtype=np.float32)
        gray = 0.299 * rgb[:, :, 0] + 0.587 * rgb[:, :, 1] + 0.114 * rgb[:, :, 2]
        radius = self.window // 2
        local_mean = self._box_mean(gray, radius)
        local_square_mean = self._box_mean(gray * gray, radius)
        local_variance = np.maximum(local_square_mean - local_mean * local_mean, 0.0)
        local_std = np.sqrt(local_variance)
        deviation = np.abs(gray - local_mean)
        zscore = deviation / (local_std + 4.0)
        score = 1.0 / (1.0 + np.exp(-self.sensitivity * (zscore - 1.0)))
        result: np.ndarray = np.clip(score, 0.0, 1.0).astype(np.float32)
        return result

    def predict(self, image: np.ndarray, *, threshold: float = 0.6, label: str = "unknown_surface_anomaly") -> SegmentationMask:
        return SegmentationMask(
            class_id=-1,
            label=validate_label(label, strict=False),
            probability=self.score_map(image),
            threshold=float(threshold),
        )

    def provenance(self) -> dict[str, Any]:
        return {
            "backend": self.backend_id,
            "identifier": "reference_anomaly_baseline@1",
            "weight_digest": None,
            "calibrated_probability": False,
            "status": "reference_backend_not_a_trained_model",
            "score_semantics": "uncalibrated_visual_anomaly_score_not_probability",
        }


class AnomalibAdapter:
    backend_id = "anomalib"

    def __init__(
        self,
        method: str = "efficientad",
        *,
        scorer: Callable[[np.ndarray], np.ndarray] | None = None,
        threshold: float = 0.5,
        threshold_provenance: str | None = None,
        label: str = "unknown_surface_anomaly",
    ) -> None:
        self.metadata = method_metadata(method)
        self.method = str(self.metadata["method"])
        if not 0.0 <= threshold <= 1.0:
            raise ModelError("threshold must be in [0, 1]", stage="anomalyadapter")
        self.scorer = scorer
        self.threshold = float(threshold)
        self.threshold_provenance = threshold_provenance
        self.label = validate_label(label, strict=False)

    @staticmethod
    def package_available() -> bool:
        return anomalib_available()

    def score_map(self, image: np.ndarray) -> np.ndarray:
        if self.scorer is None:
            raise ModelError(
                "anomalib adapter requires an injected validated scorer; package installation alone is not a validated inference path",
                stage="anomalyadapter",
                details={"method": self.method, "package_available": anomalib_available()},
            )
        rgb = ensure_rgb(image)
        raw = np.asarray(self.scorer(rgb), dtype=np.float32)
        if raw.ndim != 2 or raw.shape != rgb.shape[:2]:
            raise ModelError("anomaly scorer output must match image height and width", stage="anomalyadapter", details={"output_shape": list(raw.shape)})
        if not np.all(np.isfinite(raw)):
            raise ModelError("anomaly scorer produced non-finite values", stage="anomalyadapter")
        if float(raw.min()) < 0.0 or float(raw.max()) > 1.0:
            raise ModelError("anomaly score map must lie in [0, 1]", stage="anomalyadapter")
        return raw

    def predict(self, image: np.ndarray) -> SegmentationMask:
        if self.threshold_provenance is None:
            raise ModelError("anomaly threshold requires declared provenance", stage="anomalyadapter")
        return SegmentationMask(
            class_id=-1,
            label=self.label,
            probability=self.score_map(image),
            threshold=self.threshold,
        )

    def provenance(self) -> dict[str, Any]:
        return {
            "backend": self.backend_id,
            "identifier": f"anomalib-{self.method}",
            "method": self.method,
            "weight_digest": None,
            "calibrated_probability": False,
            "experimental": True,
            "threshold": self.threshold,
            "threshold_provenance": self.threshold_provenance,
            "license_status": self.metadata["license_status"],
            "score_semantics": "anomaly_score_not_defect_probability_unless_calibrated",
            "package_available": anomalib_available(),
        }
