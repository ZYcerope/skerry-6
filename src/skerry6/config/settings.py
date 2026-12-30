from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


class ResourceLimits(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    max_file_bytes: int = Field(default=256 * 1024 * 1024, gt=0)
    max_width: int = Field(default=30000, gt=0)
    max_height: int = Field(default=30000, gt=0)
    max_pixels: int = Field(default=300_000_000, gt=0)
    max_decoded_bytes: int = Field(default=1024 * 1024 * 1024, gt=0)


class VideoLimits(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    max_frames: int = Field(default=500, gt=0)
    stride: int = Field(default=1, gt=0)
    max_queue: int = Field(default=4, gt=0)
    max_duration_seconds: float = Field(default=600.0, gt=0)


class QualityThresholds(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    blur_min_laplacian_variance: float = Field(default=35.0, ge=0.0)
    dark_mean_luma: float = Field(default=40.0, ge=0.0)
    bright_mean_luma: float = Field(default=215.0, le=255.0)
    clipped_dark_fraction_max: float = Field(default=0.35, ge=0.0, le=1.0)
    clipped_bright_fraction_max: float = Field(default=0.20, ge=0.0, le=1.0)
    glare_fraction_max: float = Field(default=0.12, ge=0.0, le=1.0)
    contrast_min_std: float = Field(default=12.0, ge=0.0)
    min_effective_short_edge: int = Field(default=320, gt=0)
    min_effective_short_edge_thin: int = Field(default=640, gt=0)


class TilingSettings(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    tile_size: int = Field(default=640, gt=0)
    overlap: int = Field(default=96, ge=0)
    max_tiles: int = Field(default=256, gt=0)
    confidence_threshold: float = Field(default=0.25, ge=0.0, le=1.0)
    iou_merge_threshold: float = Field(default=0.5, ge=0.0, le=1.0)

    @model_validator(mode="after")
    def check_overlap(self) -> TilingSettings:
        if self.overlap >= self.tile_size:
            raise ValueError("overlap must be smaller than tile_size")
        return self


class InspectionConfig(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    task: Literal["object_detection", "surface_segmentation", "quality_only"] = "surface_segmentation"
    preset: Literal["fast", "balanced", "full"] = "balanced"
    scan_max_edge: int = Field(default=1600, gt=0)
    resources: ResourceLimits = Field(default_factory=ResourceLimits)
    quality: QualityThresholds = Field(default_factory=QualityThresholds)
    tiling: TilingSettings = Field(default_factory=TilingSettings)
    apply_orientation: bool = True
    apply_undistortion: bool = False
    calibration_id: str | None = None
    backend: Literal["reference", "rfdetr"] = "reference"
    seed: int = 0
