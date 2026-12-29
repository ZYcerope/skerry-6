from __future__ import annotations

import numpy as np
import pytest

from skerry6.processing.color import (
    bgr_to_rgb,
    ensure_rgb,
    normalize_rgb,
    rgb_to_bgr,
    to_float01,
    to_uint8,
)
from skerry6.processing.orientation import apply_orientation, oriented_dimensions
from skerry6.utils.errors import InputValidationError


def test_rgb_bgr_roundtrip_preserves_channels():
    red = np.zeros((4, 5, 3), dtype=np.uint8)
    red[:, :, 0] = 255
    bgr = rgb_to_bgr(red)
    assert bgr[0, 0, 0] == 0
    assert bgr[0, 0, 2] == 255
    assert np.array_equal(bgr_to_rgb(bgr), red)


def test_ensure_rgb_handles_gray_and_alpha():
    gray = np.full((3, 4), 120, dtype=np.uint8)
    assert ensure_rgb(gray).shape == (3, 4, 3)
    rgba = np.zeros((3, 4, 4), dtype=np.uint8)
    rgba[:, :, 3] = 255
    assert ensure_rgb(rgba).shape == (3, 4, 3)
    with pytest.raises(InputValidationError):
        ensure_rgb(np.zeros((3, 4, 5), dtype=np.uint8))


def test_float_conversions():
    array = np.array([0, 128, 255], dtype=np.uint8)
    as_float = to_float01(array)
    assert as_float.max() <= 1.0
    assert np.array_equal(to_uint8(as_float), array)
    assert to_uint8(np.array([0.0, 0.5, 1.0], dtype=np.float32)).tolist() == [0, 128, 255]


def test_normalize_rejects_zero_std():
    with pytest.raises(InputValidationError):
        normalize_rgb(np.zeros((2, 2, 3), dtype=np.uint8), (0.5, 0.5, 0.5), (0.2, 0.0, 0.2))


def test_normalize_has_expected_shape():
    out = normalize_rgb(np.full((4, 4, 3), 128, dtype=np.uint8), (0.5, 0.5, 0.5), (0.25, 0.25, 0.25))
    assert out.shape == (4, 4, 3)
    assert abs(float(out[0, 0, 0]) - (128 / 255.0 - 0.5) / 0.25) < 1e-5


def test_orientation_one_is_copy():
    array = np.arange(18).reshape(2, 3, 3)
    out = apply_orientation(array, 1)
    assert np.array_equal(out, array)
    assert out is not array


def test_orientation_six_rotates_clockwise():
    array = np.arange(6).reshape(2, 3)
    out = apply_orientation(array, 6)
    assert out.shape == (3, 2)
    assert out.tolist() == [[3, 0], [4, 1], [5, 2]]


def test_orientation_dimensions():
    assert oriented_dimensions(640, 480, 1) == (640, 480)
    assert oriented_dimensions(640, 480, 3) == (640, 480)
    for code in (5, 6, 7, 8):
        assert oriented_dimensions(640, 480, code) == (480, 640)


def test_orientation_mirror_codes():
    array = np.array([[1, 2], [3, 4]])
    assert apply_orientation(array, 2).tolist() == [[2, 1], [4, 3]]
    assert apply_orientation(array, 3).tolist() == [[4, 3], [2, 1]]
    assert apply_orientation(array, 4).tolist() == [[3, 4], [1, 2]]
    assert apply_orientation(array, 5).tolist() == [[1, 3], [2, 4]]
    assert apply_orientation(array, 7).tolist() == [[4, 2], [3, 1]]
    assert apply_orientation(array, 8).tolist() == [[2, 4], [1, 3]]
