from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image
from tests.conftest import make_calibration_payload

from skerry6.camera.calibration import CameraCalibration
from skerry6.camera.geometry import ReferencePlane
from skerry6.camera.pose import RigidTransform
from skerry6.config.settings import InspectionConfig, TilingSettings
from skerry6.geospatial.association import GeospatialContext
from skerry6.io.videoinput import (
    bounded_queue_depth,
    decode_frames,
    timestamp_diagnostics,
    video_source_record,
)
from skerry6.models.unetbaseline import ClassicalSurfaceBaseline
from skerry6.pipeline.runner import inspect_image, inspect_video
from skerry6.runtime.backends import probe_backends
from skerry6.utils.errors import ModelError, SkerryError
from skerry6.vision.segmentation import connected_components


def test_full_image_pipeline_writes_valid_bundle(crack_png: Path, tmp_path: Path):
    output = tmp_path / "evidence.json"
    result = inspect_image(crack_png, InspectionConfig(), output_path=output)
    bundle = result.bundle
    assert output.exists()
    stored = json.loads(output.read_text(encoding="utf-8"))
    assert stored["bundle_id"] == bundle["bundle_id"]
    assert bundle["schema_version"] == "1.0.0"
    assert bundle["product_milestone"] == "01.0 BETA"
    assert bundle["task"] == "surface_segmentation"
    assert bundle["asset"]["working_width"] == 640
    assert bundle["segmentation"]["source_coordinate_restoration"] == "full_frame_blended_overlap"
    assert bundle["segmentation"]["area_pixels"] > 0
    assert bundle["anomalies"]["summary"]["candidate_count"] >= 1
    assert bundle["measurements"]["measurement_basis"] == "image_space_pixels"
    assert bundle["measurements"]["metric_measurement"] is None
    assert bundle["geospatial"]["available"] is False
    assert bundle["human_review_status"] == "pending_review"
    assert "geospatial:missing_calibration" in bundle["warnings"]
    assert len(bundle["output_hashes"]["bundle_content"]) == 64
    assert bundle["runtime"]["backends"]["active_tiling_backend"] in ("python", "rust")
    assert "inference" in bundle["processing_timestamps"]["stage_timings_ms"]


def test_quality_only_task(crack_png: Path):
    result = inspect_image(crack_png, InspectionConfig(task="quality_only"))
    bundle = result.bundle
    assert bundle["segmentation"] is None
    assert bundle["detections"] == []
    assert bundle["model"]["backend"] == "none"
    assert bundle["quality"]["status"] in ("ok", "flagged")


def test_object_detection_reference_backend(crack_png: Path):
    result = inspect_image(crack_png, InspectionConfig(task="object_detection"))
    detections = result.bundle["detections"]
    assert len(detections) >= 1
    top = max(detections, key=lambda d: d["confidence"])
    assert top["label"] == "surface_region_candidate"
    assert top["box_convention"] == "xyxy_half_open_pixels"
    x_min, y_min, x_max, y_max = top["box"]
    assert 0 <= x_min < x_max <= 640
    assert 0 <= y_min < y_max <= 480
    assert top["confidence"] <= 1.0


def test_rfdetr_backend_reports_typed_error_when_unavailable(crack_png: Path):
    from skerry6.models.rfdetradapter import package_available

    if package_available():
        pytest.skip("rfdetr package installed; connectivity not part of CPU test path")
    with pytest.raises(ModelError):
        inspect_image(crack_png, InspectionConfig(task="object_detection", backend="rfdetr"))


def test_high_resolution_tiles_keep_line_continuous_across_boundary(tmp_path: Path):
    rng = np.random.default_rng(11)
    image = np.clip(190 + rng.normal(0, 2, (600, 900, 3)), 0, 255).astype(np.uint8)
    image[50:550, 255:258] = 20
    path = tmp_path / "wide.png"
    Image.fromarray(image, mode="RGB").save(path)
    config = InspectionConfig(tiling=TilingSettings(tile_size=256, overlap=64, max_tiles=64))
    result = inspect_image(path, config)
    bundle = result.bundle
    assert len(bundle["preprocessing"]["operations"][1]["tiles"]) > 1
    assert bundle["segmentation"]["width"] == 900
    assert bundle["segmentation"]["height"] == 600
    from skerry6.vision.segmentation import decode_rle

    binary = decode_rle(bundle["segmentation"]["rle"])
    labels, count = connected_components(binary)
    areas = [int(np.count_nonzero(labels == component)) for component in range(1, count + 1)]
    assert max(areas) >= 1500
    largest = labels == (int(np.argmax(areas)) + 1)
    assert largest[:, 255:258].sum() == 1500
    assert binary[300, 255:258].all()


def test_geospatial_association_available_with_full_context(crack_png: Path):
    calibration = CameraCalibration.model_validate(make_calibration_payload(distortion_model="none", distortion_coefficients=[]))
    pose = RigidTransform.from_euler(0.0, 180.0, 0.0, (0.0, 0.0, 5.0))
    plane = ReferencePlane(origin=(0.0, 0.0, 0.0), normal=(0.0, 0.0, 1.0))
    context = GeospatialContext(calibration, pose, plane, "EPSG:32650", 0.5, "rtk_fix_and_checkpoints", "EPSG:32650")
    result = inspect_image(crack_png, InspectionConfig(), geospatial_context=context)
    geospatial = result.bundle["geospatial"]
    assert geospatial["available"] is True
    assert geospatial["status"] == "estimated"
    assert geospatial["crs"] == "EPSG:32650"
    assert geospatial["uncertainty"]["horizontal_m"] == 0.5
    assert len(geospatial["coordinates"]) >= 1
    assert all(len(point) == 2 for point in geospatial["coordinates"])
    assert geospatial["accuracy_type"] == "estimated_horizontal"
    from skerry6.evidence.export import bundle_to_geojson

    collection = bundle_to_geojson(result.bundle)
    assert collection["type"] == "FeatureCollection"
    assert len(collection["features"]) == len(geospatial["coordinates"])


def test_geospatial_rejects_unvalidated_calibration(crack_png: Path):
    calibration = CameraCalibration.model_validate(make_calibration_payload(distortion_model="none", distortion_coefficients=[], held_out_validation=False, status="provisional"))
    pose = RigidTransform.from_euler(0.0, 180.0, 0.0, (0.0, 0.0, 5.0))
    plane = ReferencePlane(origin=(0.0, 0.0, 0.0), normal=(0.0, 0.0, 1.0))
    context = GeospatialContext(calibration, pose, plane, "EPSG:32650", 0.5, "rtk", "EPSG:32650")
    result = inspect_image(crack_png, InspectionConfig(), geospatial_context=context)
    assert result.bundle["geospatial"]["available"] is False
    assert "calibration_not_validated" in result.bundle["geospatial"]["reason_codes"]


def test_video_sequence_processing(tmp_path: Path, crack_image):
    frames_dir = tmp_path / "frames"
    frames_dir.mkdir()
    for index in range(4):
        Image.fromarray(np.roll(crack_image, index, axis=1), mode="RGB").save(frames_dir / f"frame{index:03d}.png")
    out_dir = tmp_path / "evidence"
    result = inspect_video(frames_dir, output_dir=out_dir, stride=2, max_frames=2)
    assert result.frame_count == 2
    assert result.errors == []
    assert [frame["frame_index"] for frame in result.frames] == [0, 2]
    assert result.source["kind"] == "image_sequence"
    for frame in result.frames:
        assert frame["evidence_path"] and Path(frame["evidence_path"]).exists()
        assert len(frame["bundle_id"]) == 32


def test_decode_frames_limits_and_timestamps(tmp_path: Path, crack_image):
    frames_dir = tmp_path / "frames"
    frames_dir.mkdir()
    for index in range(5):
        Image.fromarray(crack_image, mode="RGB").save(frames_dir / f"f{index:02d}.png")
    frames = list(decode_frames(frames_dir, stride=1, max_frames=3))
    assert len(frames) == 3
    times = [frame.presentation_time_s for frame in frames]
    assert times == sorted(times)
    diagnostics = timestamp_diagnostics([0.0, 0.033, 0.033, 0.02, None, 0.1])
    assert diagnostics["duplicate_indices"] == [2]
    assert diagnostics["non_monotonic_indices"] == [3]
    assert diagnostics["missing_indices"] == [4]
    assert diagnostics["clean"] is False
    record = video_source_record(frames_dir)
    assert record["sha256"] is None
    with pytest.raises(SkerryError):
        list(decode_frames(frames_dir, stride=0))


def test_bounded_queue_depth_holds_window(tmp_path: Path, crack_image):
    frames_dir = tmp_path / "frames"
    frames_dir.mkdir()
    for index in range(5):
        Image.fromarray(crack_image, mode="RGB").save(frames_dir / f"f{index:02d}.png")
    window = bounded_queue_depth(decode_frames(frames_dir, stride=1, max_frames=5), max_queue=2)
    assert [frame.frame_index for frame in window] == [3, 4]


def test_corrupted_input_fails_safely(tmp_path: Path):
    path = tmp_path / "broken.jpg"
    path.write_bytes(b"\xff\xd8\xff\xe0" + b"0" * 50)
    with pytest.raises(SkerryError):
        inspect_image(path)
    text = tmp_path / "notes.png"
    text.write_text("not an image", encoding="utf-8")
    with pytest.raises(SkerryError):
        inspect_image(text)


def test_baseline_handles_tiny_and_flat_images():
    baseline = ClassicalSurfaceBaseline()
    tiny = np.zeros((2, 2, 3), dtype=np.uint8)
    assert float(baseline.probability_map(tiny).max()) == 0.0
    flat = np.full((64, 64, 3), 180, dtype=np.uint8)
    assert float(baseline.probability_map(flat).max()) == 0.0


def test_backends_probe_reports_required_stack():
    caps = probe_backends()
    assert caps["numpy"]["available"] is True
    assert caps["pillow"]["available"] is True
    assert caps["pydantic"]["available"] is True
