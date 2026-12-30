from __future__ import annotations

import numpy as np
import pytest

from skerry6.processing.photometric import (
    apply_gamma,
    compare_predictions,
    denoise_median3,
    normalize_illumination,
    to_grayscale_rgb,
)
from skerry6.processing.registration import register_repeat_survey
from skerry6.utils.errors import InputValidationError


def _gradient_image() -> np.ndarray:
    x = np.linspace(20, 235, 96, dtype=np.float32)
    base = np.tile(x, (64, 1))
    rgb = np.stack([base, base * 0.9, base * 0.8], axis=2)
    return np.clip(rgb, 0, 255).astype(np.uint8)


def test_illumination_normalization_preserves_original_and_is_deterministic():
    image = _gradient_image()
    original = image.copy()
    normalized, record = normalize_illumination(image, block_size=16, strength=0.5)
    assert np.array_equal(image, original)
    assert normalized.shape == image.shape
    assert record["original_digest"] != record["derived_digest"]
    assert record["original_preserved"] is True
    again, _ = normalize_illumination(image, block_size=16, strength=0.5)
    assert np.array_equal(normalized, again)
    assert np.array_equal(to_grayscale_rgb(image)[0][:, :, 0], to_grayscale_rgb(image)[0][:, :, 1])


def test_gamma_and_median_filter_validate_and_change():
    image = _gradient_image()
    corrected, record = apply_gamma(image, 0.5)
    assert corrected.mean() >= image.mean()
    assert record["operation"] == "gamma"
    with pytest.raises(InputValidationError):
        apply_gamma(image, 0.0)
    denoised, denoise_record = denoise_median3(image)
    assert denoised.shape == image.shape
    assert denoise_record["invents_detail"] is False
    with pytest.raises(InputValidationError):
        normalize_illumination(image, strength=2.0)


def test_prediction_comparison_detects_false_defect_creation():
    original = np.zeros((20, 20), dtype=bool)
    normalized = original.copy()
    normalized[0:5, 0:5] = True
    report = compare_predictions(original, normalized, max_changed_fraction=0.01)
    assert report["created_pixels"] == 25
    assert report["removed_pixels"] == 0
    assert report["exceeds_tolerance"] is True
    assert report["warning"] == "normalization_alters_prediction_substantially"
    with pytest.raises(InputValidationError):
        compare_predictions(original, np.zeros((10, 10), dtype=bool))


def test_repeat_survey_registration_recovers_translation():
    rng = np.random.default_rng(11)
    earlier = np.full((96, 96, 3), 120, dtype=np.uint8)
    patch = rng.integers(40, 200, size=(56, 56, 3), dtype=np.uint8)
    earlier[20:76, 20:76] = patch
    later = np.roll(earlier, shift=(6, -9), axis=(0, 1))
    report = register_repeat_survey(earlier, later)
    assert report["status"] == "registered"
    assert report["transform"]["dx"] == 9
    assert report["transform"]["dy"] == -6
    assert report["forced_alignment"] is False
    assert report["residual_mean_abs"] is not None
    assert report["residual_mean_abs"] < 10.0
    assert report["confidence"] > 0.5
    assert report["overlap_fraction"] > 0.5


def test_repeat_survey_registration_rejects_shape_and_unrelated_content():
    image = np.full((64, 64, 3), 120, dtype=np.uint8)
    truncated = image[:32]
    mismatch = register_repeat_survey(image, truncated)
    assert mismatch["status"] == "registration_failed"
    assert "shape_mismatch" in mismatch["reason_codes"]
    rng = np.random.default_rng(1)
    unrelated_a = rng.integers(0, 255, size=(64, 64, 3), dtype=np.uint8)
    unrelated_b = rng.integers(0, 255, size=(64, 64, 3), dtype=np.uint8)
    unrelated = register_repeat_survey(unrelated_a, unrelated_b)
    assert unrelated["status"] in ("registration_failed", "registration_uncertain")
    assert unrelated["forced_alignment"] is False
