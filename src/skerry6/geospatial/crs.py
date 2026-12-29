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
