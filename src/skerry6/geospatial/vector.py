from __future__ import annotations

from typing import Any

from skerry6.utils.errors import GeospatialError


def feature_collection(crs: str, features: list[dict[str, Any]]) -> dict[str, Any]:
    if not crs.upper().startswith("EPSG:"):
        raise GeospatialError("GeoJSON export requires an EPSG CRS identifier", stage="vector")
    for feature in features:
        geometry = feature.get("geometry")
        if not isinstance(geometry, dict) or geometry.get("type") not in ("Point", "Polygon", "LineString"):
            raise GeospatialError("feature geometry is invalid", stage="vector")
    return {
        "type": "FeatureCollection",
        "name": "skerry6_evidence",
        "crs": {"type": "name", "properties": {"name": crs}},
        "features": features,
    }


def point_feature(coordinates: list[float], properties: dict[str, Any]) -> dict[str, Any]:
    if len(coordinates) not in (2, 3):
        raise GeospatialError("point coordinates must have two or three values", stage="vector")
    return {"type": "Feature", "geometry": {"type": "Point", "coordinates": coordinates}, "properties": properties}


def polygon_feature(ring: list[list[float]], properties: dict[str, Any]) -> dict[str, Any]:
    if len(ring) < 3:
        raise GeospatialError("polygon ring requires at least three points", stage="vector")
    closed = list(ring) + [ring[0]] if ring[0] != ring[-1] else list(ring)
    return {"type": "Feature", "geometry": {"type": "Polygon", "coordinates": [closed]}, "properties": properties}
