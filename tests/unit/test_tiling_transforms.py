from __future__ import annotations

import numpy as np
import pytest

from skerry6.processing.tiling import (
    Tile,
    blend_weights,
    map_box_to_source,
    plan_tiles,
    tile_coverage_mask,
)
from skerry6.processing.transforms import (
    LetterboxTransform,
    PreprocessingRecord,
    letterbox_image,
    resize_bilinear,
)
from skerry6.utils.errors import InputValidationError, ResourceLimitError


def test_small_image_single_tile():
    tiles = plan_tiles(300, 200, 640, 96, 16)
    assert tiles == [Tile(index=0, x=0, y=0, width=300, height=200)]


def test_non_divisible_dimensions_fully_covered():
    tiles = plan_tiles(1000, 700, 640, 64, 16)
    grid = tile_coverage_mask(tiles, 1000, 700)
    assert all(all(row) for row in grid)
    assert len(tiles) == 4
    assert max(t.x_max for t in tiles) == 1000
    assert max(t.y_max for t in tiles) == 700


def test_deterministic_order_and_unique_indices():
    first = plan_tiles(1300, 900, 512, 64, 64)
    second = plan_tiles(1300, 900, 512, 64, 64)
    assert first == second
    assert [t.index for t in first] == list(range(len(first)))


def test_tile_limit_raises():
    with pytest.raises(ResourceLimitError):
        plan_tiles(4000, 4000, 512, 32, 4)


def test_invalid_inputs_raise():
    with pytest.raises(InputValidationError):
        plan_tiles(0, 10, 64, 8, 4)
    with pytest.raises(InputValidationError):
        plan_tiles(100, 100, 0, 0, 4)
    with pytest.raises(InputValidationError):
        plan_tiles(100, 100, 64, 64, 4)
    with pytest.raises(InputValidationError):
        plan_tiles(100, 100, 64, -1, 4)
    with pytest.raises(InputValidationError):
        plan_tiles(100, 100, 64, 8, 0)


def test_map_box_to_source_clips_and_offsets():
    tile = Tile(index=1, x=360, y=60, width=640, height=640)
    mapped = map_box_to_source((-10.0, 5.0, 700.0, 900.0), tile, 1000, 700)
    assert mapped == (350.0, 65.0, 1000.0, 700.0)


def test_blend_weights_lower_at_internal_edges():
    tile = Tile(index=0, x=360, y=0, width=100, height=100)
    weights = blend_weights(tile, True, False, 20)
    assert weights[0][0] < 1.0
    assert weights[0][99] < 1.0
    assert weights[0][50] == 1.0


def test_resize_bilinear_identity_and_shape():
    array = np.zeros((10, 20, 3), dtype=np.uint8)
    array[2, 3] = 255
    assert np.array_equal(resize_bilinear(array, 10, 20), array)
    resized = resize_bilinear(array, 20, 40)
    assert resized.shape == (20, 40, 3)
    assert resized.dtype == np.uint8


def test_letterbox_roundtrip_coordinates():
    image = np.zeros((480, 640, 3), dtype=np.uint8)
    canvas, transform = letterbox_image(image, 640, 640)
    assert canvas.shape == (640, 640, 3)
    assert transform.resized_width == 640
    assert transform.resized_height == 480
    assert transform.pad_y == 80
    box = (10.0, 20.0, 110.0, 220.0)
    model_box = transform.to_model(box)
    assert model_box == pytest.approx((10.0, 100.0, 110.0, 300.0))
    assert transform.to_source(model_box) == pytest.approx(box)


def test_letterbox_restores_coordinates_for_portrait():
    image = np.zeros((1000, 500, 3), dtype=np.uint8)
    _, transform = letterbox_image(image, 640, 640)
    box = (50.0, 100.0, 250.0, 800.0)
    assert transform.to_source(transform.to_model(box)) == pytest.approx(box)


def test_letterbox_transform_clamps_to_source():
    transform = LetterboxTransform.create(640, 480, 640, 640)
    clamped = transform.to_source((-50.0, -50.0, 5000.0, 5000.0))
    assert clamped == (0.0, 0.0, 640.0, 480.0)


def test_preprocessing_record_is_append_only():
    record = PreprocessingRecord(transform_id="t0")
    updated = record.add({"op": "resize"})
    assert record.operations == []
    assert updated.transform_id == "t0:1"
    assert updated.to_dict()["operations"] == [{"op": "resize"}]
