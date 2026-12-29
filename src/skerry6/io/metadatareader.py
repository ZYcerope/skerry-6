from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from PIL import ExifTags, Image

from skerry6.evidence.hashing import sha256_file

FORMAT_SIGNATURES: dict[str, tuple[bytes, ...]] = {
    "JPEG": (b"\xff\xd8\xff",),
    "PNG": (b"\x89PNG\r\n\x1a\n",),
    "TIFF": (b"II*\x00", b"MM\x00*"),
    "WEBP": (b"RIFF",),
}

SUPPORTED_FORMATS = tuple(FORMAT_SIGNATURES)


def detect_signature(header: bytes) -> str | None:
    for name, signatures in FORMAT_SIGNATURES.items():
        for signature in signatures:
            if header.startswith(signature):
                if name == "WEBP":
                    if len(header) >= 12 and header[8:12] == b"WEBP":
                        return name
                    continue
                return name
    return None


def _rational_to_float(value: Any) -> float | None:
    try:
        if isinstance(value, tuple) and len(value) == 2:
            if value[1] == 0:
                return None
            return float(value[0]) / float(value[1])
        return float(value)
    except (TypeError, ValueError, ZeroDivisionError):
        return None


def _parse_gps(info: dict[int, Any]) -> tuple[dict[str, float], str | None]:
    lat = info.get(2)
    lat_ref = info.get(1)
    lon_ref = info.get(3)
    lon = info.get(4)
    if not (lat and lon and lat_ref and lon_ref):
        return {}, None
    try:
        lat_raw = [_rational_to_float(part) for part in lat]
        lon_raw = [_rational_to_float(part) for part in lon]
        if len(lat_raw) < 3 or len(lon_raw) < 3:
            return {}, "gps_malformed"
        if any(part is None for part in lat_raw[:3] + lon_raw[:3]):
            return {}, "gps_malformed"
        lat_parts = [float(part) for part in lat_raw[:3] if part is not None]
        lon_parts = [float(part) for part in lon_raw[:3] if part is not None]
        lat_value = lat_parts[0] + lat_parts[1] / 60.0 + lat_parts[2] / 3600.0
        lon_value = lon_parts[0] + lon_parts[1] / 60.0 + lon_parts[2] / 3600.0
        if str(lat_ref).upper().startswith("S"):
            lat_value = -lat_value
        if str(lon_ref).upper().startswith("W"):
            lon_value = -lon_value
        if not (-90.0 <= lat_value <= 90.0 and -180.0 <= lon_value <= 180.0):
            return {}, "gps_out_of_range"
        altitude = _rational_to_float(info.get(6))
        payload: dict[str, float] = {"latitude": round(lat_value, 7), "longitude": round(lon_value, 7)}
        if altitude is not None:
            payload["altitude_m"] = altitude
        return payload, None
    except Exception:
        return {}, "gps_malformed"


def _parse_timestamp(raw: str | None) -> tuple[str | None, str | None]:
    if not raw:
        return None, None
    text = raw.strip().rstrip("\x00").replace("/", ":").replace("-", ":")
    for fmt in ("%Y:%m:%d %H:%M:%S", "%Y:%m:%d %H:%M:%S.%f"):
        try:
            naive = datetime.strptime(text, fmt)
            return naive.replace(tzinfo=UTC).isoformat(), "assumed_utc"
        except ValueError:
            continue
    return None, "timestamp_unparseable"


def read_image_metadata(path: str | Path) -> dict[str, Any]:
    target = Path(path)
    with open(target, "rb") as handle:
        header = handle.read(32)
    file_format = detect_signature(header)
    payload: dict[str, Any] = {
        "format": file_format,
        "file_bytes": target.stat().st_size,
        "sha256": sha256_file(target),
        "width": None,
        "height": None,
        "channels": None,
        "exif_orientation": 1,
        "make": None,
        "model": None,
        "focal_length_mm": None,
        "sensor_width_mm": None,
        "timestamp": None,
        "timestamp_timezone_status": None,
        "gps": {},
        "metadata_warnings": [],
    }
    if file_format is None:
        return payload
    try:
        with Image.open(target) as image:
            payload["width"], payload["height"] = image.size
            payload["channels"] = len(image.getbands())
            if image.format and image.format != file_format:
                payload["metadata_warnings"].append("format_mismatch")
            exif = image.getexif()
    except Exception:
        payload["metadata_warnings"].append("exif_unreadable")
        return payload
    if not exif:
        return payload
    named = {ExifTags.TAGS.get(key, str(key)): value for key, value in exif.items()}
    orientation = named.get("Orientation")
    if isinstance(orientation, int) and 1 <= orientation <= 8:
        payload["exif_orientation"] = orientation
    else:
        payload["exif_orientation"] = 1
    payload["make"] = str(named["Make"]).strip() if named.get("Make") else None
    payload["model"] = str(named["Model"]).strip() if named.get("Model") else None
    focal = _rational_to_float(named.get("FocalLength"))
    if focal is not None and focal > 0:
        payload["focal_length_mm"] = focal
    timestamp, status = _parse_timestamp(named.get("DateTimeOriginal") or named.get("DateTime"))
    payload["timestamp"] = timestamp
    payload["timestamp_timezone_status"] = status
    gps_ifd = named.get("GPSInfo")
    if isinstance(gps_ifd, dict):
        decoded = {ExifTags.GPSTAGS.get(key, str(key)): value for key, value in gps_ifd.items()}
        remapped = {
            1: decoded.get("GPSLatitudeRef"),
            2: decoded.get("GPSLatitude"),
            3: decoded.get("GPSLongitudeRef"),
            4: decoded.get("GPSLongitude"),
            6: decoded.get("GPSAltitude"),
        }
        gps, gps_warning = _parse_gps(remapped)
        payload["gps"] = gps
        if gps_warning:
            payload["metadata_warnings"].append(gps_warning)
    return payload
