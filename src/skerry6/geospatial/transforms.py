from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from skerry6.geospatial.crs import parse_crs, transform_point
from skerry6.utils.errors import GeospatialError


@dataclass(frozen=True)
class TransformStep:
    source_crs: str
    target_crs: str
    method: str


@dataclass(frozen=True)
class TransformChain:
    chain_id: str
    steps: tuple[TransformStep, ...] = field(default_factory=tuple)

    def append(self, step: TransformStep) -> TransformChain:
        parse_crs(step.source_crs)
        parse_crs(step.target_crs)
        if self.steps and self.steps[-1].target_crs.upper() != step.source_crs.upper():
            raise GeospatialError("transform chain steps are not contiguous", stage="transforms")
        return TransformChain(chain_id=self.chain_id, steps=(*self.steps, step))

    def apply(self, x: float, y: float) -> tuple[float, float]:
        if not self.steps:
            return float(x), float(y)
        current_x, current_y = float(x), float(y)
        for step in self.steps:
            current_x, current_y = transform_point(current_x, current_y, step.source_crs, step.target_crs)
        return current_x, current_y

    def to_dict(self) -> dict[str, Any]:
        return {
            "chain_id": self.chain_id,
            "steps": [{"source_crs": s.source_crs, "target_crs": s.target_crs, "method": s.method} for s in self.steps],
        }


def significant_digits_for_uncertainty(uncertainty_m: float | None) -> int:
    if uncertainty_m is None or uncertainty_m <= 0:
        return 0
    if uncertainty_m >= 100:
        return 0
    if uncertainty_m >= 10:
        return 1
    if uncertainty_m >= 1:
        return 2
    if uncertainty_m >= 0.1:
        return 3
    return 4


def format_with_uncertainty(value: float, uncertainty_m: float | None) -> float:
    digits = significant_digits_for_uncertainty(uncertainty_m)
    if digits == 0:
        return round(value, 1 if uncertainty_m is None else 0)
    return round(value, digits)
