from __future__ import annotations

from pathlib import Path

import numpy as np

from skerry6.evidence.validation import validate_evidence_completeness
from skerry6.pipeline.runner import inspect_image
from skerry6.processing.quality import assess_image_quality
from skerry6.version import __version__

ALLOWED_RECOMMENDATIONS = {"accept", "accept_with_warning", "review", "reject", "request_recapture", "require_review"}
KNOWN_WARNINGS = {
    "likely_blur",
    "underexposed",
    "overexposed",
    "shadow_clipping",
    "highlight_clipping",
    "glare",
    "low_contrast",
    "low_resolution",
    "low_resolution_for_thin_surface",
    "likely_motion_blur",
    "high_noise",
    "compression_artifacts",
    "uneven_illumination",
    "calibration_not_validated",
    "insufficient_resolution_for_target_defect",
}


def _synthetic_image(index: int, rng: np.random.Generator) -> np.ndarray:
    if index % 25 == 0:
        large = np.clip(180 + rng.normal(0, 4, (720, 960, 3)), 0, 255).astype(np.uint8)
        large[100:620, 478:481] = 30
        return large
    variant = index % 6
    height = 32 + (index % 5) * 4
    width = 32 + (index % 7) * 4
    if variant == 0:
        image = np.full((height, width, 3), 180, dtype=np.uint8)
    elif variant == 1:
        image = np.clip(128 + rng.normal(0, 25, (height, width, 3)), 0, 255).astype(np.uint8)
    elif variant == 2:
        gradient = np.linspace(20, 235, width, dtype=np.float32)
        image = np.clip(np.tile(gradient, (height, 1))[:, :, None] + np.zeros((1, 1, 3)), 0, 255).astype(np.uint8)
    elif variant == 3:
        image = np.full((height, width, 3), 190, dtype=np.uint8)
        image[height // 4 : height - height // 4, width // 2 - 1 : width // 2 + 2] = 20
    elif variant == 4:
        image = np.full((height, width, 3), 250, dtype=np.uint8)
        image[::3, :] = 120
    else:
        image = rng.integers(0, 256, size=(height, width, 3), dtype=np.uint8)
    if index % 11 == 0:
        image = np.clip(image.astype(np.float32) * 0.05, 0, 255).astype(np.uint8)
    return image


def test_quality_gate_handles_1200_synthetic_images():
    rng = np.random.default_rng(20261230)
    processed = 0
    recommendations: set[str] = set()
    warnings_seen: set[str] = set()
    for index in range(1200):
        image = _synthetic_image(index, rng)
        report = assess_image_quality(image, task="surface_segmentation")
        processed += 1
        assert report["status"] in ("ok", "flagged")
        assert report["recommendation"] in ALLOWED_RECOMMENDATIONS
        assert set(report["warnings"]) <= KNOWN_WARNINGS
        assert len(report["processing_trace"]) == 7
        assert report["signals"]["width"] == int(image.shape[1])
        assert report["signals"]["height"] == int(image.shape[0])
        recommendations.add(str(report["recommendation"]))
        warnings_seen.update(str(code) for code in report["warnings"])
    assert processed == 1200
    assert len(recommendations) >= 2
    assert "likely_blur" in warnings_seen
    assert "underexposed" in warnings_seen


def test_quality_gate_is_deterministic_across_bulk_batch():
    rng = np.random.default_rng(7)
    first_batch = [assess_image_quality(_synthetic_image(index, rng), task="object_detection") for index in range(50)]
    rng = np.random.default_rng(7)
    second_batch = [assess_image_quality(_synthetic_image(index, rng), task="object_detection") for index in range(50)]
    for first, second in zip(first_batch, second_batch, strict=True):
        assert first["signals"] == second["signals"]
        assert first["warnings"] == second["warnings"]
        assert first["processing_trace"] == second["processing_trace"]


def test_bulk_pipeline_bundle_validation(tmp_path: Path):
    rng = np.random.default_rng(11)
    from PIL import Image

    for index in range(24):
        image = _synthetic_image(index + 3, rng)
        path = tmp_path / f"bulk_{index:03d}.png"
        Image.fromarray(image, mode="RGB").save(path)
        result = inspect_image(path, None)
        bundle = result.bundle
        assert bundle["software_version"] == __version__
        assert validate_evidence_completeness(bundle)["complete"] is True
        assert len(bundle["processing_timestamps"]["stage_timings_ms"]) >= 4
        path.unlink()


def test_project_license_is_polyform_noncommercial():
    root = Path(__file__).resolve().parents[2]
    license_text = (root / "LICENSE").read_text(encoding="utf-8")
    assert "PolyForm Noncommercial License 1.0.0" in license_text
    assert "Required Notice: Copyright 2026 Skerry-6 Maintainer" in license_text
    assert "https://polyformproject.org/licenses/noncommercial/1.0.0" in license_text
    assert 'license = "PolyForm-Noncommercial-1.0.0"' in (root / "pyproject.toml").read_text(encoding="utf-8")
    assert "license: PolyForm-Noncommercial-1.0.0" in (root / "CITATION.cff").read_text(encoding="utf-8")
    assert "PolyForm Noncommercial License 1.0.0" in (root / "NOTICE").read_text(encoding="utf-8")
