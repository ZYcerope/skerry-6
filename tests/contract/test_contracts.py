from __future__ import annotations

from pathlib import Path

import pytest

from skerry6 import PRODUCT_MILESTONE, SCHEMA_VERSION, SNAPSHOT_DATE, __version__
from skerry6.config.settings import InspectionConfig
from skerry6.evidence.manifests import validate_bundle
from skerry6.evidence.records import EvidenceBundleModel, ImageMetadataRecord
from skerry6.models.manifests import ModelManifest
from skerry6.pipeline.runner import inspect_image
from skerry6.processing.tiling import plan_tiles
from skerry6.runtime.native import (
    native_available,
    native_box_iou,
    native_decode_rle,
    native_encode_rle,
    native_module,
    native_plan_tiles,
)
from skerry6.vision.postprocess import iou
from skerry6.vision.segmentation import decode_rle, encode_rle


def test_version_constants_are_aligned():
    assert __version__ == "0.2.20"
    assert PRODUCT_MILESTONE == "01.0 BETA"
    assert SNAPSHOT_DATE == "2026-12-29"
    assert SCHEMA_VERSION == "1.0.0"


def test_evidence_bundle_schema_roundtrip(crack_png: Path):
    bundle = inspect_image(crack_png, InspectionConfig()).bundle
    model = EvidenceBundleModel.model_validate(bundle)
    assert model.schema_version == "1.0.0"
    dumped = model.model_dump()
    assert dumped["bundle_id"] == bundle["bundle_id"]
    assert validate_bundle(bundle)
    assert "detections" in dumped and "geospatial" in dumped and "non_claims" in dumped


def test_image_metadata_record_rejects_negative_dimensions():
    with pytest.raises(Exception):
        ImageMetadataRecord(asset_id="a", source_name="a.png", sha256="a" * 64, format="PNG", file_bytes=1, source_width=-1, source_height=10, working_width=1, working_height=10)
    with pytest.raises(Exception):
        ImageMetadataRecord(asset_id="a", source_name="a.png", sha256="a" * 64, format="PNG", file_bytes=1, source_width=10, source_height=10, working_width=10, working_height=10, metadata_quality="weird")


def test_model_manifest_contract_rejects_unknown_fields():
    with pytest.raises(Exception):
        ModelManifest.model_validate({"model_id": "m", "model_version": "1", "architecture_family": "rf-detr", "code_license": "Apache-2.0", "weight_license": "Apache-2.0", "input_height": 640, "input_width": 640, "extra_field": 1})


@pytest.mark.skipif(not native_available(), reason="rust extension skerry6native is not installed")
def test_python_rust_tiling_parity_property():
    cases = [(1, 1), (100, 100), (640, 480), (1000, 700), (1280, 720), (900, 1300), (2048, 1536)]
    configs = [(64, 0, 128), (256, 32, 128), (640, 96, 256), (512, 64, 512), (333, 17, 1024)]
    module = native_module()
    assert module is not None
    for width, height in cases:
        for tile_size, overlap, max_tiles in configs:
            from skerry6.utils.errors import ResourceLimitError

            try:
                python_tiles = plan_tiles(width, height, tile_size, overlap, max_tiles)
            except ResourceLimitError:
                with pytest.raises(Exception):
                    module.plan_tiles_native(width, height, tile_size, overlap, max_tiles)
                continue
            native = native_plan_tiles(width, height, tile_size, overlap, max_tiles)
            assert native == [(t.index, t.x, t.y, t.width, t.height) for t in python_tiles]


@pytest.mark.skipif(not native_available(), reason="rust extension skerry6native is not installed")
def test_python_rust_geometry_and_rle_parity():
    boxes = [
        ((0.0, 0.0, 10.0, 10.0), (0.0, 0.0, 10.0, 10.0)),
        ((0.0, 0.0, 10.0, 10.0), (5.0, 5.0, 15.0, 15.0)),
        ((0.0, 0.0, 10.0, 10.0), (50.0, 50.0, 60.0, 60.0)),
        ((-5.0, -5.0, 15.0, 15.0), (0.0, 0.0, 10.0, 10.0)),
    ]
    for a, b in boxes:
        native = native_box_iou(a, b)
        assert native == pytest.approx(iou(a, b), abs=1e-12)
    import numpy as np

    rng = np.random.default_rng(5)
    for shape in [(1, 1), (3, 7), (16, 16), (31, 19)]:
        mask = rng.random(shape) > 0.55
        counts = encode_rle(mask)["counts"]
        assert native_encode_rle(mask.reshape(-1).tolist()) == counts
        assert native_decode_rle(counts, mask.size) == mask.reshape(-1).tolist()
        assert np.array_equal(decode_rle(encode_rle(mask)), mask)
