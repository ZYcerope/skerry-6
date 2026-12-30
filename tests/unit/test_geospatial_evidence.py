from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from tests.conftest import make_calibration_payload

from skerry6.camera.calibration import CameraCalibration
from skerry6.camera.geometry import ReferencePlane
from skerry6.camera.pose import RigidTransform
from skerry6.evidence.export import atomic_write_json, bundle_to_geojson, export_bundle
from skerry6.evidence.hashing import canonical_digest, sha256_bytes, sha256_file
from skerry6.evidence.manifests import build_bundle_id, manifest_digest, validate_bundle
from skerry6.geospatial.association import (
    GeospatialContext,
    associate_pixel_points,
    camera_position_record,
)
from skerry6.geospatial.crs import (
    parse_crs,
    transform_point,
    web_mercator_to_wgs84,
    wgs84_to_web_mercator,
)
from skerry6.geospatial.geometry import (
    bbox_of_polygons,
    centroid,
    circle_polygon,
    point_in_polygon,
    polygon_area,
)
from skerry6.geospatial.raster import geotiff_bounds_record
from skerry6.geospatial.transforms import (
    TransformChain,
    TransformStep,
    format_with_uncertainty,
    significant_digits_for_uncertainty,
)
from skerry6.geospatial.vector import feature_collection, point_feature, polygon_feature
from skerry6.utils.errors import EvidenceError, GeospatialError


def test_crs_parsing():
    assert parse_crs("epsg:4326").identifier == "EPSG:4326"
    assert parse_crs("EPSG:3857").kind == "projected"
    assert parse_crs("EPSG:32650").units == "metre"
    assert parse_crs("EPSG:32760").kind == "projected"
    assert parse_crs("EPSG:25832").kind == "projected"
    with pytest.raises(GeospatialError):
        parse_crs("")
    with pytest.raises(GeospatialError):
        parse_crs("EPSG:0")
    with pytest.raises(GeospatialError):
        parse_crs("not-a-crs")


def test_web_mercator_roundtrip():
    x, y = wgs84_to_web_mercator(106.8272, -6.1751)
    lon, lat = web_mercator_to_wgs84(x, y)
    assert lon == pytest.approx(106.8272, abs=1e-7)
    assert lat == pytest.approx(-6.1751, abs=1e-7)
    with pytest.raises(GeospatialError):
        wgs84_to_web_mercator(200.0, 0.0)
    with pytest.raises(GeospatialError):
        wgs84_to_web_mercator(0.0, 89.0)


def test_transform_point_identity_and_bounds():
    assert transform_point(1.0, 2.0, "EPSG:4326", "EPSG:4326") == (1.0, 2.0)
    with pytest.raises(GeospatialError):
        transform_point(float("nan"), 0.0, "EPSG:4326", "EPSG:3857")


def test_transform_chain_validation():
    chain = TransformChain("chain")
    chain = chain.append(TransformStep("EPSG:4326", "EPSG:3857", "web_mercator"))
    x, y = chain.apply(106.8, -6.2)
    assert x > 0 and y < 0
    with pytest.raises(GeospatialError):
        chain.append(TransformStep("EPSG:32650", "EPSG:4326", "mismatch"))
    assert chain.to_dict()["steps"][0]["target_crs"] == "EPSG:3857"


def test_uncertainty_formatting():
    assert significant_digits_for_uncertainty(None) == 0
    assert significant_digits_for_uncertainty(50.0) == 1
    assert significant_digits_for_uncertainty(5.0) == 2
    assert significant_digits_for_uncertainty(0.05) == 4
    assert format_with_uncertainty(123.456, 10.0) == 123.5


def test_association_unavailable_without_context():
    result = associate_pixel_points(np.array([[10.0, 10.0]]), GeospatialContext(None, None, None, None, None, None))
    assert result["available"] is False
    assert "missing_calibration" in result["reason_codes"]
    assert "missing_camera_pose" in result["reason_codes"]
    assert "missing_scene_geometry_or_reference_plane" in result["reason_codes"]
    assert "missing_source_crs" in result["reason_codes"]
    assert "missing_uncertainty_model" in result["reason_codes"]


def test_association_available_with_full_context():
    calibration = CameraCalibration.model_validate(make_calibration_payload(distortion_model="none", distortion_coefficients=[]))
    pose = RigidTransform.from_euler(0.0, 180.0, 0.0, (0.0, 0.0, 5.0))
    plane = ReferencePlane(origin=(0.0, 0.0, 0.0), normal=(0.0, 0.0, 1.0))
    context = GeospatialContext(calibration, pose, plane, "EPSG:32650", 0.25, "rtk_fix_and_checkpoints", "EPSG:32650")
    result = associate_pixel_points(np.array([[320.0, 240.0]]), context)
    assert result["available"] is True
    assert result["crs"] == "EPSG:32650"
    assert result["accuracy_type"] == "estimated_horizontal"
    assert result["coordinates"][0] == [0.0, 0.0]
    assert result["uncertainty"]["horizontal_m"] == 0.25
    assert result["transform_chain"]["steps"][0]["source_crs"] == "EPSG:32650"


def test_association_rejects_metric_to_geographic_shortcut():
    calibration = CameraCalibration.model_validate(make_calibration_payload(distortion_model="none", distortion_coefficients=[]))
    pose = RigidTransform.from_euler(0.0, 180.0, 0.0, (0.0, 0.0, 5.0))
    plane = ReferencePlane(origin=(0.0, 0.0, 0.0), normal=(0.0, 0.0, 1.0))
    context = GeospatialContext(calibration, pose, plane, "EPSG:32650", 0.25, "rtk", "EPSG:4326")
    result = associate_pixel_points(np.array([[320.0, 240.0]]), context)
    assert result["available"] is False
    assert any("cannot_map_to_geographic" in reason for reason in result["reason_codes"])


def test_camera_position_record_is_not_object_coordinate():
    record = camera_position_record(-6.2, 106.8, "exif_gps")
    assert record["is_object_coordinate"] is False
    assert record["type"] == "camera_position_not_object_position"
    with pytest.raises(GeospatialError):
        camera_position_record(100.0, 0.0, "exif_gps")


def test_geospatial_geometry():
    square = [(0.0, 0.0), (10.0, 0.0), (10.0, 10.0), (0.0, 10.0)]
    assert polygon_area(square) == pytest.approx(100.0)
    assert centroid(square) == pytest.approx((5.0, 5.0))
    assert point_in_polygon((5.0, 5.0), square) is True
    assert point_in_polygon((15.0, 5.0), square) is False
    circle = circle_polygon((0.0, 0.0), 2.0, segments=32)
    assert polygon_area(circle) == pytest.approx(np.pi * 4.0, rel=0.02)
    assert bbox_of_polygons([square])["x_max"] == 10.0
    with pytest.raises(GeospatialError):
        polygon_area([(0.0, 0.0), (1.0, 1.0)])
    with pytest.raises(GeospatialError):
        circle_polygon((0.0, 0.0), 0.0)


def test_vector_output():
    collection = feature_collection("EPSG:32650", [point_feature([1.0, 2.0], {"k": "v"}), polygon_feature([[0, 0], [1, 0], [1, 1]], {})])
    assert collection["type"] == "FeatureCollection"
    assert collection["features"][1]["geometry"]["coordinates"][0][-1] == [0, 0]
    with pytest.raises(GeospatialError):
        feature_collection("local", [])
    with pytest.raises(GeospatialError):
        polygon_feature([[0, 0], [1, 1]], {})


def test_raster_bounds_record():
    record = geotiff_bounds_record(100.0, 200.0, 0.5, 0.5, 10, 20, "EPSG:32650")
    assert record["bounds"] == {"x_min": 100.0, "y_max": 200.0, "x_max": 105.0, "y_min": 190.0}
    with pytest.raises(GeospatialError):
        geotiff_bounds_record(0, 0, 0.0, 1.0, 10, 10, "EPSG:32650")


def test_hashing_helpers(tmp_path: Path):
    path = tmp_path / "data.bin"
    path.write_bytes(b"abc")
    assert sha256_file(path) == sha256_bytes(b"abc")
    assert canonical_digest({"b": 1, "a": 2}) == canonical_digest({"a": 2, "b": 1})
    assert len(build_bundle_id("a" * 64, "m", "c")) == 32


def minimal_bundle():
    return {
        "schema_version": "1.0.0",
        "bundle_id": "abc",
        "software_version": "0.2.23",
        "product_milestone": "01.0 BETA",
        "task": "surface_segmentation",
        "asset": {"asset_id": "a" * 64, "sha256": "a" * 64, "source_width": 10, "source_height": 10},
        "quality": {},
        "preprocessing": {},
        "model": {"backend": "reference", "identifier": "baseline"},
        "geospatial": {"available": False, "reason_codes": ["missing_calibration"]},
    }


def test_bundle_validation():
    bundle = minimal_bundle()
    assert "asset" in validate_bundle(bundle)
    assert len(manifest_digest(bundle)) == 64
    broken = minimal_bundle()
    del broken["model"]
    with pytest.raises(EvidenceError):
        validate_bundle(broken)
    wrong_schema = minimal_bundle()
    wrong_schema["schema_version"] = "9.9.9"
    with pytest.raises(EvidenceError):
        validate_bundle(wrong_schema)
    claim = minimal_bundle()
    claim["model"]["claims"] = "structurally safe"
    with pytest.raises(EvidenceError):
        validate_bundle(claim)


def test_export_roundtrip_and_geojson(tmp_path: Path):
    bundle = minimal_bundle()
    target = tmp_path / "evidence.json"
    export_bundle(bundle, target)
    assert json.loads(target.read_text(encoding="utf-8"))["bundle_id"] == "abc"
    with pytest.raises(EvidenceError):
        bundle_to_geojson(bundle)
    geo_bundle = minimal_bundle()
    geo_bundle["geospatial"] = {
        "available": True,
        "crs": "EPSG:32650",
        "accuracy_type": "estimated_horizontal",
        "uncertainty": {"horizontal_m": 0.5},
        "coordinates": [[100.0, 200.0]],
    }
    collection = bundle_to_geojson(geo_bundle)
    assert collection["features"][0]["geometry"]["type"] == "Point"
    atomic_write_json(tmp_path / "atomic.json", {"ok": True})
    assert json.loads((tmp_path / "atomic.json").read_text(encoding="utf-8"))["ok"] is True
