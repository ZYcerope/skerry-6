from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class InspectionResult:
    bundle: dict[str, Any]
    output_path: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return dict(self.bundle)


@dataclass(frozen=True)
class VideoInspectionResult:
    source: dict[str, Any]
    frames: list[dict[str, Any]]
    frame_count: int
    errors: list[dict[str, Any]]
    tracking: dict[str, Any] | None = None
