from __future__ import annotations

import numpy as np
import pytest
from PIL import Image

from skerry6.config.settings import ResourceLimits
from skerry6.io.imageinput import load_image
from skerry6.io.metadatareader import detect_signature, read_image_metadata
from skerry6.utils.errors import InputValidationError, ResourceLimitError, UnsupportedFormatError


def test_load_png_rgb(crack_png):
    image, record = load_image(crack_png)
    assert image.shape == (480, 640, 3)
    assert image.dtype == np.uint8
    assert record["format"] == "PNG"
    assert record["color_space"] == "RGB"
    assert record["working_width"] == 640
    assert record["working_height"] == 480
    assert len(record["sha256"]) == 64
    assert record["asset_id"] == record["sha256"]


@pytest.mark.parametrize("extension", ["jpg", "tiff"])
def test_load_supported_formats(tmp_path, crack_image, extension):
    path = tmp_path / f"image.{extension}"
    Image.fromarray(crack_image, mode="RGB").save(path)
    image, record = load_image(path)
    assert image.shape == crack_image.shape
    assert record["format"] == ("JPEG" if extension == "jpg" else "TIFF")


def test_missing_file_raises(tmp_path):
    with pytest.raises(InputValidationError):
        load_image(tmp_path / "absent.png")


def test_empty_file_raises(tmp_path):
    path = tmp_path / "empty.png"
    path.write_bytes(b"")
    with pytest.raises(InputValidationError):
        load_image(path)


def test_wrong_signature_raises(tmp_path):
    path = tmp_path / "fake.png"
    path.write_bytes(b"this is not an image file at all")
    with pytest.raises(UnsupportedFormatError):
        load_image(path)


def test_truncated_png_raises(tmp_path, crack_png):
    data = crack_png.read_bytes()
    truncated = tmp_path / "truncated.png"
    truncated.write_bytes(data[: len(data) // 3])
    with pytest.raises(InputValidationError):
        load_image(truncated)


def test_file_size_limit(crack_png):
    with pytest.raises(ResourceLimitError):
        load_image(crack_png, ResourceLimits(max_file_bytes=10))


def test_dimension_limit(crack_png):
    with pytest.raises(ResourceLimitError):
        load_image(crack_png, ResourceLimits(max_width=100))
    with pytest.raises(ResourceLimitError):
        load_image(crack_png, ResourceLimits(max_height=100))


def test_pixel_limit(crack_png):
    with pytest.raises(ResourceLimitError):
        load_image(crack_png, ResourceLimits(max_pixels=1000))


def test_decoded_memory_limit(crack_png):
    with pytest.raises(ResourceLimitError):
        load_image(crack_png, ResourceLimits(max_decoded_bytes=1000))


def test_exif_orientation_applied_without_mutating_source(tmp_path, crack_image):
    path = tmp_path / "rotated.jpg"
    exif = Image.Exif()
    exif[274] = 6
    Image.fromarray(crack_image, mode="RGB").save(path, exif=exif.tobytes())
    before = path.read_bytes()
    image, record = load_image(path)
    assert record["exif_orientation"] == 6
    assert record["orientation_applied"] is True
    assert record["source_width"] == 640
    assert record["source_height"] == 480
    assert record["working_width"] == 480
    assert record["working_height"] == 640
    assert image.shape == (640, 480, 3)
    assert path.read_bytes() == before


def test_orientation_can_be_disabled(tmp_path, crack_image):
    path = tmp_path / "rotated.jpg"
    exif = Image.Exif()
    exif[274] = 6
    Image.fromarray(crack_image, mode="RGB").save(path, exif=exif.tobytes())
    image, record = load_image(path, apply_orientation_flag=False)
    assert record["orientation_applied"] is False
    assert image.shape == (480, 640, 3)


def test_signature_detection():
    assert detect_signature(b"\xff\xd8\xff\xe0" + b"\x00" * 8) == "JPEG"
    assert detect_signature(b"\x89PNG\r\n\x1a\n") == "PNG"
    assert detect_signature(b"II*\x00" + b"\x00" * 8) == "TIFF"
    assert detect_signature(b"RIFF\x00\x00\x00\x00WEBP") == "WEBP"
    assert detect_signature(b"RIFF\x00\x00\x00\x00WAVE") is None
    assert detect_signature(b"GIF89a") is None


def test_metadata_missing_exif_is_flagged_safely(smooth_image, tmp_path):
    path = tmp_path / "plain.png"
    Image.fromarray(smooth_image, mode="RGB").save(path)
    metadata = read_image_metadata(path)
    assert metadata["exif_orientation"] == 1
    assert metadata["timestamp"] is None
    assert metadata["gps"] == {}


def test_gps_parsing_and_refs():
    from skerry6.io.metadatareader import _parse_gps

    gps, warning = _parse_gps({1: "N", 2: ((6, 1), (12, 1), (30, 1)), 3: "W", 4: ((106, 1), (49, 1), (12, 1)), 6: (750, 1)})
    assert warning is None
    assert abs(gps["latitude"] - 6.2083333) < 1e-6
    assert abs(gps["longitude"] + 106.82) < 1e-6
    assert gps["altitude_m"] == 750.0


def test_gps_out_of_range_rejected():
    from skerry6.io.metadatareader import _parse_gps

    gps, warning = _parse_gps({1: "N", 2: ((95, 1), (0, 1), (0, 1)), 3: "E", 4: ((10, 1), (0, 1), (0, 1))})
    assert gps == {}
    assert warning == "gps_out_of_range"


def test_timestamp_parsing():
    from skerry6.io.metadatareader import _parse_timestamp

    value, status = _parse_timestamp("2026:12:29 10:15:30")
    assert value == "2026-12-29T10:15:30+00:00"
    assert status == "assumed_utc"
    bad, bad_status = _parse_timestamp("not a date")
    assert bad is None
    assert bad_status == "timestamp_unparseable"
