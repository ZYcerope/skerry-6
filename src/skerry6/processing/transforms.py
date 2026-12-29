from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np


@dataclass(frozen=True)
class LetterboxTransform:
    source_width: int
    source_height: int
    target_width: int
    target_height: int
    scale: float
    pad_x: int
    pad_y: int
    resized_width: int
    resized_height: int

    @staticmethod
    def create(source_width: int, source_height: int, target_width: int, target_height: int) -> LetterboxTransform:
        scale = min(target_width / source_width, target_height / source_height)
        resized_width = max(1, int(round(source_width * scale)))
        resized_height = max(1, int(round(source_height * scale)))
        pad_x = (target_width - resized_width) // 2
        pad_y = (target_height - resized_height) // 2
        return LetterboxTransform(
            source_width=source_width,
            source_height=source_height,
            target_width=target_width,
            target_height=target_height,
            scale=scale,
            pad_x=pad_x,
            pad_y=pad_y,
            resized_width=resized_width,
            resized_height=resized_height,
        )

    def to_model(self, box: tuple[float, float, float, float]) -> tuple[float, float, float, float]:
        x_min, y_min, x_max, y_max = box
        return (
            x_min * self.scale + self.pad_x,
            y_min * self.scale + self.pad_y,
            x_max * self.scale + self.pad_x,
            y_max * self.scale + self.pad_y,
        )

    def to_source(self, box: tuple[float, float, float, float]) -> tuple[float, float, float, float]:
        x_min, y_min, x_max, y_max = box
        return (
            min(max((x_min - self.pad_x) / self.scale, 0.0), float(self.source_width)),
            min(max((y_min - self.pad_y) / self.scale, 0.0), float(self.source_height)),
            min(max((x_max - self.pad_x) / self.scale, 0.0), float(self.source_width)),
            min(max((y_max - self.pad_y) / self.scale, 0.0), float(self.source_height)),
        )


@dataclass(frozen=True)
class PreprocessingRecord:
    transform_id: str
    operations: list[dict[str, Any]] = field(default_factory=list)

    def add(self, operation: dict[str, Any]) -> PreprocessingRecord:
        return PreprocessingRecord(
            transform_id=f"{self.transform_id}:{len(self.operations) + 1}",
            operations=[*self.operations, operation],
        )

    def to_dict(self) -> dict[str, Any]:
        return {"transform_id": self.transform_id, "operations": list(self.operations)}


def resize_bilinear(array: np.ndarray, target_height: int, target_width: int) -> np.ndarray:
    source_height, source_width = array.shape[0], array.shape[1]
    if source_height == target_height and source_width == target_width:
        return array.copy()
    y = np.linspace(0.0, source_height - 1, target_height, dtype=np.float32)
    x = np.linspace(0.0, source_width - 1, target_width, dtype=np.float32)
    y0 = np.floor(y).astype(np.int64)
    x0 = np.floor(x).astype(np.int64)
    y1 = np.minimum(y0 + 1, source_height - 1)
    x1 = np.minimum(x0 + 1, source_width - 1)
    wy = (y - y0).reshape(-1, 1)
    wx = (x - x0).reshape(1, -1)
    if array.ndim == 3:
        wy = wy[:, :, None]
        wx = wx[:, :, None]
    top = array[y0][:, x0] * (1.0 - wx) + array[y0][:, x1] * wx
    bottom = array[y1][:, x0] * (1.0 - wx) + array[y1][:, x1] * wx
    blended = top * (1.0 - wy) + bottom * wy
    if array.dtype == np.uint8:
        result: np.ndarray = np.clip(np.rint(blended), 0, 255).astype(np.uint8)
        return result
    result_typed: np.ndarray = blended.astype(array.dtype)
    return result_typed


def letterbox_image(array: np.ndarray, target_width: int, target_height: int, fill: int = 114) -> tuple[np.ndarray, LetterboxTransform]:
    height, width = array.shape[0], array.shape[1]
    transform = LetterboxTransform.create(width, height, target_width, target_height)
    canvas = np.full((target_height, target_width, 3), fill, dtype=np.uint8)
    resized = resize_bilinear(array, transform.resized_height, transform.resized_width)
    canvas[
        transform.pad_y : transform.pad_y + transform.resized_height,
        transform.pad_x : transform.pad_x + transform.resized_width,
    ] = resized
    return canvas, transform
