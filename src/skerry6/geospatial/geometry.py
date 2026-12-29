from __future__ import annotations

from typing import Any

import numpy as np

from skerry6.utils.errors import GeospatialError


def polygon_area(coordinates: list[tuple[float, float]]) -> float:
    if len(coordinates) < 3:
        raise GeospatialError("polygon requires at least three vertices", stage="geospatial_geometry")
    arr = np.asarray(coordinates, dtype=np.float64)
    if not np.all(np.isfinite(arr)):
        raise GeospatialError("polygon coordinates must be finite", stage="geospatial_geometry")
    x = arr[:, 0]
    y = arr[:, 1]
    return float(0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))


def circle_polygon(center: tuple[float, float], radius: float, segments: int = 16) -> list[tuple[float, float]]:
    if radius <= 0:
        raise GeospatialError("radius must be positive", stage="geospatial_geometry")
    if segments < 3:
        raise GeospatialError("segments must be at least three", stage="geospatial_geometry")
    angles = np.linspace(0.0, 2.0 * np.pi, segments, endpoint=False)
    return [(round(center[0] + radius * float(np.cos(a)), 3), round(center[1] + radius * float(np.sin(a)), 3)) for a in angles]


def centroid(points: list[tuple[float, float]]) -> tuple[float, float]:
    if not points:
        raise GeospatialError("centroid requires at least one point", stage="geospatial_geometry")
    arr = np.asarray(points, dtype=np.float64)
    return float(arr[:, 0].mean()), float(arr[:, 1].mean())


def point_in_polygon(point: tuple[float, float], polygon: list[tuple[float, float]]) -> bool:
    x, y = point
    inside = False
    n = len(polygon)
    for i in range(n):
        x1, y1 = polygon[i]
        x2, y2 = polygon[(i + 1) % n]
        if (y1 > y) != (y2 > y):
            intersection = (x2 - x1) * (y - y1) / (y2 - y1) + x1
            if x < intersection:
                inside = not inside
    return inside


def bbox_of_polygons(polygons: list[list[tuple[float, float]]]) -> dict[str, Any]:
    if not polygons:
        raise GeospatialError("no polygons supplied", stage="geospatial_geometry")
    xs: list[float] = []
    ys: list[float] = []
    for polygon in polygons:
        for x, y in polygon:
            xs.append(float(x))
            ys.append(float(y))
    return {"x_min": min(xs), "y_min": min(ys), "x_max": max(xs), "y_max": max(ys)}
