from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from skerry6.utils.errors import InputValidationError


def encode_rle(mask: np.ndarray) -> dict[str, Any]:
    binary = np.asarray(mask, dtype=bool)
    if binary.ndim != 2:
        raise InputValidationError("mask must be two-dimensional", stage="segmentation")
    if binary.shape[0] <= 0 or binary.shape[1] <= 0:
        raise InputValidationError("mask must not be empty", stage="segmentation")
    flat = binary.reshape(-1)
    from skerry6.runtime.cppbridge import cpp_rle_counts

    native_counts = cpp_rle_counts(flat)
    if native_counts is None:
        from skerry6.runtime.native import native_encode_rle

        native_counts = native_encode_rle(flat.tolist())
    if native_counts is not None:
        return {"size": [int(binary.shape[0]), int(binary.shape[1])], "counts": native_counts, "starts_with": False}
    counts: list[int] = []
    current = False
    run = 0
    for value in flat.tolist():
        if value == current:
            run += 1
        else:
            counts.append(run)
            current = value
            run = 1
    counts.append(run)
    return {"size": [int(binary.shape[0]), int(binary.shape[1])], "counts": counts, "starts_with": False}


def decode_rle(rle: dict[str, Any]) -> np.ndarray:
    height, width = int(rle["size"][0]), int(rle["size"][1])
    counts = [int(c) for c in rle["counts"]]
    if height <= 0 or width <= 0:
        raise InputValidationError("rle size must be positive", stage="segmentation")
    if not counts:
        raise InputValidationError("rle counts must not be empty", stage="segmentation")
    if any(count < 0 for count in counts):
        raise InputValidationError("rle counts must not be negative", stage="segmentation")
    if sum(counts) != height * width:
        raise InputValidationError("rle counts do not match mask size", stage="segmentation")
    values: list[bool] = []
    current = bool(rle.get("starts_with", False))
    for count in counts:
        values.extend([current] * count)
        current = not current
    return np.asarray(values, dtype=bool).reshape(height, width)


@dataclass(frozen=True)
class SegmentationMask:
    class_id: int
    label: str
    probability: np.ndarray
    threshold: float = 0.5

    def __post_init__(self) -> None:
        prob = np.asarray(self.probability, dtype=np.float32)
        if prob.ndim != 2:
            raise InputValidationError("probability map must be two-dimensional", stage="segmentation")
        if prob.shape[0] <= 0 or prob.shape[1] <= 0:
            raise InputValidationError("probability map must not be empty", stage="segmentation")
        if not np.all(np.isfinite(prob)):
            raise InputValidationError("probability map contains non-finite values", stage="segmentation")
        if float(prob.min()) < 0.0 or float(prob.max()) > 1.0:
            raise InputValidationError("probability values must lie in [0, 1]", stage="segmentation")
        object.__setattr__(self, "probability", prob)
        if not 0.0 <= self.threshold <= 1.0:
            raise InputValidationError("threshold must be in [0, 1]", stage="segmentation")

    def binary(self) -> np.ndarray:
        return self.probability >= self.threshold

    def area_pixels(self) -> int:
        return int(np.count_nonzero(self.binary()))

    def to_record(self) -> dict[str, Any]:
        binary = self.binary()
        return {
            "class_id": self.class_id,
            "label": self.label,
            "threshold": self.threshold,
            "height": int(binary.shape[0]),
            "width": int(binary.shape[1]),
            "area_pixels": int(np.count_nonzero(binary)),
            "area_fraction": round(float(np.mean(binary)), 8),
            "rle": encode_rle(binary),
        }


def component_stats(binary: np.ndarray, probability: np.ndarray | None = None) -> tuple[list[tuple[int, int, int, int, int, int]], list[float]] | None:
    array = np.asarray(binary, dtype=bool)
    if array.ndim != 2:
        raise InputValidationError("mask must be two-dimensional", stage="segmentation")
    from skerry6.runtime.cppbridge import cpp_component_stats

    native = cpp_component_stats(array, probability, include_labels=False)
    if native is None:
        return None
    _, stats, scores = native
    return stats, scores


def connected_components(mask: np.ndarray) -> tuple[np.ndarray, int]:
    binary = np.asarray(mask, dtype=bool)
    if binary.ndim != 2:
        raise InputValidationError("mask must be two-dimensional", stage="segmentation")
    from skerry6.runtime.cppbridge import cpp_component_stats

    native = cpp_component_stats(binary, None, include_labels=True)
    if native is not None:
        labels, stats, _ = native
        return labels, len(stats)
    height, width = binary.shape
    labels = np.zeros((height, width), dtype=np.int32)
    current = 0
    for start_y in range(height):
        for start_x in range(width):
            if not binary[start_y, start_x] or labels[start_y, start_x] != 0:
                continue
            current += 1
            stack = [(start_y, start_x)]
            labels[start_y, start_x] = current
            while stack:
                y, x = stack.pop()
                for ny, nx in ((y - 1, x), (y + 1, x), (y, x - 1), (y, x + 1)):
                    if 0 <= ny < height and 0 <= nx < width and binary[ny, nx] and labels[ny, nx] == 0:
                        labels[ny, nx] = current
                        stack.append((ny, nx))
    return labels, current


def merge_tile_probabilities(tiles_meta: list[dict[str, Any]], canonical_size: tuple[int, int], blend_overlap: bool = True) -> np.ndarray:
    height, width = canonical_size
    if len(tiles_meta) == 1:
        only = tiles_meta[0]
        prob = np.asarray(only["probability"], dtype=np.float32)
        if int(only["x"]) == 0 and int(only["y"]) == 0 and prob.shape == (height, width):
            return np.clip(prob, 0.0, 1.0)
    accumulator = np.zeros((height, width), dtype=np.float32)
    weights = np.zeros((height, width), dtype=np.float32)
    for meta in tiles_meta:
        x, y = int(meta["x"]), int(meta["y"])
        prob = np.asarray(meta["probability"], dtype=np.float32)
        tile_h, tile_w = prob.shape
        if not blend_overlap:
            weight_map = np.ones_like(prob, dtype=np.float32)
        else:
            weight_map = np.ones_like(prob, dtype=np.float32)
            overlap = int(meta.get("overlap", 0))
            at_left = x > 0
            at_top = y > 0
            at_right = x + tile_w < width
            at_bottom = y + tile_h < height
            if overlap > 0:
                horizontal_k = min(overlap, tile_w)
                if horizontal_k > 0:
                    ramp_x = np.arange(1, horizontal_k + 1, dtype=np.float32) / float(overlap + 1)
                    if at_left:
                        weight_map[:, :horizontal_k] = np.minimum(weight_map[:, :horizontal_k], ramp_x[None, :])
                    if at_right:
                        weight_map[:, tile_w - horizontal_k :] = np.minimum(weight_map[:, tile_w - horizontal_k :], ramp_x[::-1][None, :])
                vertical_k = min(overlap, tile_h)
                if vertical_k > 0:
                    ramp_y = np.arange(1, vertical_k + 1, dtype=np.float32) / float(overlap + 1)
                    if at_top:
                        weight_map[:vertical_k, :] = np.minimum(weight_map[:vertical_k, :], ramp_y[:, None])
                    if at_bottom:
                        weight_map[tile_h - vertical_k :, :] = np.minimum(weight_map[tile_h - vertical_k :, :], ramp_y[::-1][:, None])
        accumulator[y : y + tile_h, x : x + tile_w] += prob * weight_map
        weights[y : y + tile_h, x : x + tile_w] += weight_map
    merged = np.zeros((height, width), dtype=np.float32)
    valid = weights > 0
    merged[valid] = accumulator[valid] / weights[valid]
    return np.clip(merged, 0.0, 1.0)


def category_from_mask(mask: np.ndarray, label: str, class_id: int, threshold: float) -> SegmentationMask:
    return SegmentationMask(class_id=class_id, label=label, probability=np.asarray(mask, dtype=np.float32), threshold=threshold)
