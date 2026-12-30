from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np

from skerry6.models.taxonomy import DEFECT_TAXONOMY_VERSION, TAXONOMY_LABELS, validate_label
from skerry6.models.unetbaseline import ClassicalSurfaceBaseline
from skerry6.processing.color import ensure_rgb
from skerry6.utils.errors import InputValidationError
from skerry6.vision.anomalies import extract_anomaly_regions, anomaly_summary
from skerry6.vision.measurements import mask_measurements
from skerry6.vision.segmentation import SegmentationMask


def normalize_binary_mask(mask: np.ndarray, *, min_area_pixels: int = 0) -> np.ndarray:
    array = np.asarray(mask)
    if array.ndim != 2:
        raise InputValidationError("mask must be two-dimensional", stage="defectsegmenter")
    binary = array.astype(bool)
    if min_area_pixels > 0:
        from skerry6.vision.segmentation import connected_components

        labels, count = connected_components(binary)
        cleaned = np.zeros_like(binary)
        for component in range(1, count + 1):
            region = labels == component
            if int(np.count_nonzero(region)) >= min_area_pixels:
                cleaned |= region
        return cleaned
    return binary


def severity_screening(area_fraction: float) -> str:
    if area_fraction <= 0.0:
        return "screen_undetermined"
    if area_fraction < 0.01:
        return "screen_low"
    if area_fraction < 0.05:
        return "screen_moderate"
    return "screen_high"


class DefectSegmenter:
    def __init__(
        self,
        *,
        label: str = "crack_visible",
        threshold: float = 0.5,
        scorer: Callable[[np.ndarray], np.ndarray] | None = None,
        model_provenance: dict[str, Any] | None = None,
    ) -> None:
        self.label = validate_label(label)
        if not 0.0 <= threshold <= 1.0:
            raise InputValidationError("threshold must be in [0, 1]", stage="defectsegmenter")
        self.threshold = float(threshold)
        self.scorer = scorer
        self.baseline = ClassicalSurfaceBaseline(threshold=threshold)
        self.model_provenance = model_provenance or {
            "backend": "reference_surface_baseline",
            "identifier": "reference_surface_baseline@1",
            "weight_digest": None,
            "calibrated_probability": False,
            "status": "reference_backend_not_a_trained_model",
            "architecture": "local_contrast_ridge_reference",
            "code_license": "PolyForm-Noncommercial-1.0.0",
            "weight_license": "no_weights_reference_baseline",
            "commercial_review_status": "approved_reference_only",
            "preprocessor_version": "surface_baseline_v1",
        }

    @property
    def class_id(self) -> int:
        return TAXONOMY_LABELS.index(self.label)

    def score_map(self, image: np.ndarray) -> np.ndarray:
        rgb = ensure_rgb(image)
        if self.scorer is None:
            probability = self.baseline.probability_map(rgb)
            result: np.ndarray = np.clip(probability, 0.0, 1.0).astype(np.float32)
            return result
        raw = np.asarray(self.scorer(rgb), dtype=np.float32)
        if raw.ndim != 2 or raw.shape != rgb.shape[:2]:
            raise InputValidationError("segmenter scorer output shape mismatch", stage="defectsegmenter")
        if not np.all(np.isfinite(raw)):
            raise InputValidationError("segmenter scorer produced non-finite values", stage="defectsegmenter")
        return np.clip(raw, 0.0, 1.0).astype(np.float32)

    def predict(self, image: np.ndarray) -> SegmentationMask:
        return SegmentationMask(class_id=self.class_id, label=self.label, probability=self.score_map(image), threshold=self.threshold)

    def findings(
        self,
        image: np.ndarray,
        *,
        asset_id: str,
        source_image: str,
        source_sha256: str | None = None,
        min_area_pixels: int = 12,
        calibrated_scores: Callable[[float], float] | None = None,
        review_state: str = "pending_review",
    ) -> list[dict[str, Any]]:
        mask = self.predict(image)
        regions = extract_anomaly_regions(mask, min_area_pixels=min_area_pixels, max_regions=128)
        height, width = mask.probability.shape
        total_pixels = float(height * width)
        output: list[dict[str, Any]] = []
        for index, region in enumerate(regions):
            raw_score = float(region["anomaly_score"])
            box = [int(v) for v in region["bbox_xyxy"]]
            area_fraction = float(region["area_pixels"]) / total_pixels if total_pixels else 0.0
            finding_id = f"{asset_id}:{self.label}:{index}:{box[0]}:{box[1]}:{box[2]}:{box[3]}"
            output.append(
                {
                    "record_type": "DefectFinding",
                    "finding_id": finding_id,
                    "asset_id": asset_id,
                    "source_image": source_image,
                    "source_sha256": source_sha256,
                    "finding_class": self.label,
                    "taxonomy_version": DEFECT_TAXONOMY_VERSION,
                    "geometry": {"type": "bbox_xyxy", "box": box, "convention": "xyxy_half_open_pixels", "area_pixels": int(region["area_pixels"])},
                    "mask_ref": {"type": "component_of_evidence_mask", "component": int(region["component"]), "encoding": "rle_in_segmentation_record"},
                    "raw_score": round(raw_score, 6),
                    "calibrated_score": round(float(calibrated_scores(raw_score)), 6) if calibrated_scores is not None else None,
                    "uncertainty": {"score_calibrated": calibrated_scores is not None, "score_semantics": "raw_model_score_not_probability" if calibrated_scores is None else "calibrated_score"},
                    "measurement_scale": None,
                    "severity_screening": severity_screening(area_fraction),
                    "model_provenance": dict(self.model_provenance),
                    "review_state": review_state,
                    "limitations": ["visual_screening_only", "not_an_engineering_diagnosis"],
                    "visual_only": True,
                }
            )
        return output

    def record(self, image: np.ndarray) -> dict[str, Any]:
        mask = self.predict(image)
        return {
            "label": self.label,
            "taxonomy_version": DEFECT_TAXONOMY_VERSION,
            "segmentation": mask.to_record(),
            "measurements": mask_measurements(mask.binary()),
            "summary": anomaly_summary(extract_anomaly_regions(mask)),
            "model_provenance": dict(self.model_provenance),
        }
