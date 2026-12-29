from __future__ import annotations

from typing import Any

from skerry6.utils.errors import GeospatialError


def geotiff_bounds_record(origin_x: float, origin_y: float, pixel_size_x: float, pixel_size_y: float, width: int, height: int, crs: str) -> dict[str, Any]:
    if width <= 0 or height <= 0:
        raise GeospatialError("raster dimensions must be positive", stage="raster")
    if pixel_size_x <= 0 or pixel_size_y <= 0:
        raise GeospatialError("pixel sizes must be positive", stage="raster")
    if not crs.upper().startswith("EPSG:"):
        raise GeospatialError("raster CRS must be an EPSG identifier", stage="raster")
    return {
        "crs": crs,
        "width": width,
        "height": height,
        "pixel_size": [pixel_size_x, pixel_size_y],
        "bounds": {
            "x_min": round(origin_x, 4),
            "y_max": round(origin_y, 4),
            "x_max": round(origin_x + pixel_size_x * width, 4),
            "y_min": round(origin_y - pixel_size_y * height, 4),
        },
        "driver": "GTiff",
        "pyramids": "optional_not_built",
    }
