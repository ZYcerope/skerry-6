from __future__ import annotations

from skerry6.config.settings import (
    InspectionConfig,
    QualityThresholds,
    ResourceLimits,
    TilingSettings,
    VideoLimits,
)

DEFAULT_CONFIG = InspectionConfig()
DEFAULT_RESOURCES = ResourceLimits()
DEFAULT_VIDEO = VideoLimits()
DEFAULT_QUALITY = QualityThresholds()
DEFAULT_TILING = TilingSettings()

NON_CLAIMS = [
    "Image-derived observations are candidate visual indicators for human review.",
    "Crack depth, material strength, subsurface conditions and structural safety are not assessed.",
    "Geospatial coordinates are reported only when calibration, pose, scene geometry and CRS are valid.",
    "Metric measurements are reported only when a metric scale basis is supplied.",
]
