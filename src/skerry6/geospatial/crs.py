from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Any

from skerry6.utils.errors import GeospatialError

EPSG_PATTERN = re.compile(r"^EPSG:(\d+)$")
WGS84_A = 6378137.0


@dataclass(frozen=True)
class CRSReference:
    identifier: str
    kind: str
    units: str

    def to_dict(self) -> dict[str, Any]:
        return {"identifier": self.identifier, "kind": self.kind, "units": self.units}


KNOWN_CRS: dict[str, CRSReference] = {
    "EPSG:4326": CRSReference("EPSG:4326", "geographic", "degree"),
    "EPSG:3857": CRSReference("EPSG:3857", "projected", "metre"),
    "EPSG:32650": CRSReference("EPSG:32650", "projected", "metre"),
    "EPSG:25832": CRSReference("EPSG:25832", "projected", "metre"),
}


def parse_crs(identifier: str) -> CRSReference:
    if not isinstance(identifier, str) or not identifier.strip():
        raise GeospatialError("CRS identifier is empty", stage="crs")
    text = identifier.strip().upper()
    match = EPSG_PATTERN.match(text)
    if match:
        code = int(match.group(1))
        if code <= 0 or code > 999999:
            raise GeospatialError("EPSG code is out of range", stage="crs", details={"identifier": text})
        canonical = f"EPSG:{code}"
        if canonical in KNOWN_CRS:
            return KNOWN_CRS[canonical]
        if 32601 <= code <= 32660 or 32701 <= code <= 32760:
            return CRSReference(canonical, "projected", "metre")
        return CRSReference(canonical, "unknown", "unknown")
    if text.startswith(("GEOGCS[", "PROJCS[", "GEOGCRS[", "PROJCRS[")):
        return CRSReference(text, "wkt", "unknown")
    raise GeospatialError("CRS identifier is not a supported EPSG code or WKT definition", stage="crs", details={"identifier": identifier[:64]})


CRS_AXIS_ORDERS: dict[str, str] = {
    "EPSG:4326": "latitude_longitude_authority_order",
    "EPSG:3857": "easting_northing",
}


def crs_metadata(identifier: str) -> dict[str, Any]:
    reference = parse_crs(identifier)
    axis_order = CRS_AXIS_ORDERS.get(reference.identifier)
    if axis_order is None:
        axis_order = "easting_northing" if reference.kind == "projected" else "unknown"
    return {
        "identifier": reference.identifier,
        "kind": reference.kind,
        "units": reference.units,
        "axis_order": axis_order,
        "horizontal_datum": "WGS84" if reference.identifier in ("EPSG:4326", "EPSG:3857") else ("unknown" if reference.kind != "unknown" else None),
        "vertical_datum": None,
        "coordinate_epoch": None,
        "transform_api_coordinate_order": "x_y_always_xy_for_transform_point",
        "valid": reference.kind != "unknown" or reference.identifier.startswith(("GEOGCS[", "PROJCS[", "GEOGCRS[", "PROJCRS[")),
        "caveats": [] if reference.kind != "unknown" else ["unrecognized_epsg_metadata_requires_external_crs_definition"],
    }


def validate_crs_metadata(
    identifier: str,
    *,
    axis_order: str | None = None,
    units: str | None = None,
    vertical_datum: str | None = None,
    declared_kind: str | None = None,
) -> dict[str, Any]:
    metadata = crs_metadata(identifier)
    issues: list[str] = []
    if metadata["kind"] == "unknown":
        issues.append("unknown_crs_definition")
    if declared_kind is not None and declared_kind != metadata["kind"]:
        issues.append("contradictory_crs_kind")
    if units is not None:
        normalized = units.strip().lower()
        allowed = {str(metadata["units"]).lower(), "meter", "metre", "m", "degree", "degrees", "deg"}
        if normalized not in allowed:
            issues.append("contradictory_units")
        if metadata["kind"] == "geographic" and normalized in ("meter", "metre", "m"):
            issues.append("geographic_crs_declared_in_metres")
        if metadata["kind"] == "projected" and normalized in ("degree", "degrees", "deg"):
            issues.append("projected_crs_declared_in_degrees")
    if axis_order is not None:
        normalized_order = axis_order.strip().lower()
        expected = str(metadata["axis_order"]).lower()
        accepted = {expected, "lat_lon", "lon_lat", "lat_lon_authority", "east_north", "e_n", "x_y", "xy", "unknown"}
        if normalized_order not in accepted:
            issues.append("contradictory_axis_order")
        if metadata["identifier"] == "EPSG:4326" and normalized_order in ("east_north", "e_n", "x_y", "xy"):
            issues.append("geographic_crs_declared_as_projected_axis_order")
    return {
        "valid": not issues,
        "issues": sorted(set(issues)),
        "metadata": metadata,
        "vertical_datum_declared": vertical_datum is not None,
        "vertical_datum": vertical_datum,
    }


def _pyproj_transformer(source: str, target: str) -> Any | None:
    try:
        from pyproj import Transformer
    except Exception:
        return None
    return Transformer.from_crs(source, target, always_xy=True)


def web_mercator_to_wgs84(x: float, y: float) -> tuple[float, float]:
    if not (math.isfinite(x) and math.isfinite(y)):
        raise GeospatialError("coordinates must be finite", stage="crs")
    limit = 20037508.342789244
    if abs(x) > limit or abs(y) > limit:
        raise GeospatialError("coordinates outside web mercator bounds", stage="crs")
    longitude = x / WGS84_A * 180.0 / math.pi
    latitude = (2.0 * math.atan(math.exp(y / WGS84_A)) - math.pi / 2.0) * 180.0 / math.pi
    return longitude, latitude


def wgs84_to_web_mercator(lon: float, lat: float) -> tuple[float, float]:
    if not (math.isfinite(lon) and math.isfinite(lat)):
        raise GeospatialError("coordinates must be finite", stage="crs")
    if not (-180.0 <= lon <= 180.0) or not (-85.05112878 <= lat <= 85.05112878):
        raise GeospatialError("coordinates outside web mercator latitude or longitude bounds", stage="crs")
    x = WGS84_A * math.radians(lon)
    y = WGS84_A * math.log(math.tan(math.pi / 4.0 + math.radians(lat) / 2.0))
    return x, y


def transform_point(x: float, y: float, source_crs: str, target_crs: str) -> tuple[float, float]:
    source = parse_crs(source_crs)
    target = parse_crs(target_crs)
    if source.identifier == target.identifier:
        return float(x), float(y)
    if source.identifier == "EPSG:4326" and target.identifier == "EPSG:3857":
        return wgs84_to_web_mercator(x, y)
    if source.identifier == "EPSG:3857" and target.identifier == "EPSG:4326":
        return web_mercator_to_wgs84(x, y)
    transformer = _pyproj_transformer(source.identifier, target.identifier)
    if transformer is None:
        raise GeospatialError(
            "transformation requires pyproj for this CRS pair",
            stage="crs",
            details={"source": source.identifier, "target": target.identifier},
        )
    lon_like, lat_like = transformer.transform(x, y)
    if lon_like is None or lat_like is None:
        raise GeospatialError("transformation returned no result", stage="crs")
    return float(lon_like), float(lat_like)
