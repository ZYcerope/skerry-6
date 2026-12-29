from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol

from skerry6.utils.errors import InputValidationError

BOX_CONVENTION = "xyxy_half_open_pixels"


@dataclass(frozen=True)
class Detection:
    class_id: int
    label: str
    confidence: float
    box: tuple[float, float, float, float]
    clipped: bool = False
    normalized_box: tuple[float, float, float, float] | None = None
    tile_index: int | None = None
    extra: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not 0.0 <= self.confidence <= 1.0:
            raise InputValidationError("confidence must be in [0, 1]", stage="detection")
        x_min, y_min, x_max, y_max = self.box
        if not (x_max > x_min and y_max > y_min):
            raise InputValidationError("box must have positive area", stage="detection")
        if self.normalized_box is not None:
            nx_min, ny_min, nx_max, ny_max = self.normalized_box
            if not (0.0 <= nx_min < nx_max <= 1.0 and 0.0 <= ny_min < ny_max <= 1.0):
                raise InputValidationError("normalized box must lie in [0, 1]", stage="detection")

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "class_id": self.class_id,
            "label": self.label,
            "confidence": round(self.confidence, 6),
            "box": [round(float(v), 3) for v in self.box],
            "box_convention": BOX_CONVENTION,
            "clipped": self.clipped,
            "tile_index": self.tile_index,
        }
        if self.normalized_box is not None:
            payload["normalized_box"] = [round(float(v), 6) for v in self.normalized_box]
        if self.extra:
            payload["extra"] = dict(self.extra)
        return payload


class DetectionBackend(Protocol):
    backend_id: str

    def predict(self, image_rgb: Any) -> list[Detection]: ...
