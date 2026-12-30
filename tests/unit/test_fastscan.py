from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from skerry6.config.settings import InspectionConfig
from skerry6.datasets.licensecheck import ALLOWLIST_VERSION, classify_license, qualify_image_license
from skerry6.evidence.validation import validate_evidence_completeness
from skerry6.models.unetbaseline import ClassicalSurfaceBaseline
from skerry6.pipeline.runner import inspect_image
from skerry6.processing.quality import assess_image_quality
from skerry6.runtime import cppbridge
from skerry6.vision.anomalies import extract_anomaly_regions
from skerry6.vision.measurements import mask_measurements
from skerry6.vision.segmentation import (
    SegmentationMask,
    component_stats,
    connected_components,
    decode_rle,
    encode_rle,
)

PYTHON_FALLBACK_CODE = (
    "import json, numpy as np\n"
    "from skerry6.processing.quality import assess_image_quality\n"
    "from skerry6.models.unetbaseline import ClassicalSurfaceBaseline\n"
    "from skerry6.vision.segmentation import encode_rle, connected_components\n"
    "rng = np.random.default_rng(17)\n"
    "image = np.clip(170 + rng.normal(0, 9, (96, 128, 3)), 0, 255).astype(np.uint8)\n"
    "image[16:80, 63:66] = 20\n"
    "report = assess_image_quality(image)\n"
    "probability = ClassicalSurfaceBaseline().probability_map(image)\n"
    "mask = (image[:, :, 0] < 90) | (image[:, :, 1] > 185)\n"
    "rle = encode_rle(mask)\n"
    "labels, count = connected_components(mask)\n"
    "print(json.dumps({'signals': report['signals'], 'probability_sum': float(probability.sum()), 'probability_max': float(probability.max()), 'rle_head': rle['counts'][:12], 'component_count': count, 'labels_shape': list(labels.shape)}))\n"
)


def _fallback_payload() -> dict[str, object]:
    env = dict(os.environ)
    env["SKERRY6_FORCE_PYTHON"] = "1"
    completed = subprocess.run([sys.executable, "-c", PYTHON_FALLBACK_CODE], capture_output=True, text=True, check=False, env=env)
    assert completed.returncode == 0, completed.stderr
    import json

    return dict(json.loads(completed.stdout))


def test_native_quality_baseline_and_components_match_python_fallback():
    if not cppbridge.cpp_available():
        pytest.skip("C++ engine is not built in this environment")
    rng = np.random.default_rng(17)
    image = np.clip(170 + rng.normal(0, 9, (96, 128, 3)), 0, 255).astype(np.uint8)
    image[16:80, 63:66] = 20
    fallback = _fallback_payload()
    report = assess_image_quality(image)
    native_signals = report["signals"]
    python_signals = fallback["signals"]
    assert isinstance(python_signals, dict)
    assert native_signals["mean_luma"] == pytest.approx(float(python_signals["mean_luma"]), abs=0.02)
    assert native_signals["std_luma"] == pytest.approx(float(python_signals["std_luma"]), abs=0.02)
    assert native_signals["laplacian_variance"] == pytest.approx(float(python_signals["laplacian_variance"]), rel=0.02, abs=0.05)
    assert native_signals["tenengrad"] == pytest.approx(float(python_signals["tenengrad"]), rel=0.02, abs=0.05)
    assert native_signals["noise_sigma_estimate"] == pytest.approx(float(python_signals["noise_sigma_estimate"]), abs=0.05)
    assert native_signals["blockiness"] == pytest.approx(float(python_signals["blockiness"]), abs=0.01)
    assert native_signals["illumination_range"] == pytest.approx(float(python_signals["illumination_range"]), abs=0.05)
    probability = ClassicalSurfaceBaseline().probability_map(image)
    mask = (image[:, :, 0] < 90) | (image[:, :, 1] > 185)
    assert float(probability.sum()) == pytest.approx(float(fallback["probability_sum"]), rel=0.01)
    assert float(probability.max()) == pytest.approx(float(fallback["probability_max"]), abs=0.01)
    rle = encode_rle(mask)
    assert rle["counts"][:12] == fallback["rle_head"]
    assert np.array_equal(decode_rle(rle), mask)
    labels, count = connected_components(mask)
    assert count == int(fallback["component_count"])
    assert labels.shape == (96, 128)
    assert int(labels.max()) == count


def test_component_stats_match_brute_force_regions():
    rng = np.random.default_rng(5)
    mask = rng.random((40, 50)) > 0.85
    probability = rng.random((40, 50)).astype(np.float32)
    stats_result = component_stats(mask, probability)
    if stats_result is None or not cppbridge.cpp_available():
        pytest.skip("C++ engine is not built in this environment")
    stats, scores = stats_result
    labels, count = connected_components(mask)
    assert len(stats) == count
    for index, (label, x0, y0, x1, y1, area) in enumerate(stats):
        component_mask = labels == label
        assert area == int(np.count_nonzero(component_mask))
        ys, xs = np.nonzero(component_mask)
        assert (x0, y0, x1, y1) == (int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1)
        expected_score = float(probability[component_mask].mean())
        assert scores[index] == pytest.approx(expected_score, abs=1e-6)
    segment = SegmentationMask(0, "crack_candidate", probability, 0.8)
    regions = extract_anomaly_regions(segment, min_area_pixels=2, max_regions=32)
    native_measure = mask_measurements(mask >= 0.8, stats=stats)
    plain_measure = mask_measurements(mask >= 0.8)
    assert native_measure["area_pixels"] == plain_measure["area_pixels"]
    assert native_measure["bbox_xyxy"] == plain_measure["bbox_xyxy"]
    for region in regions:
        assert region["label"] == "crack_candidate"
        assert region["area_pixels"] >= 2


def test_fast_preset_handles_large_full_color_image(tmp_path: Path):
    height, width = 3000, 4000
    rng = np.random.default_rng(21)
    image = np.clip(185 + rng.normal(0, 3, (height, width, 3)), 0, 255).astype(np.uint8)
    image[300:2700, width // 2 - 2 : width // 2 + 2] = 18
    path = tmp_path / "large_4000x3000.jpg"
    Image.fromarray(image, mode="RGB").save(path, quality=90)
    config = InspectionConfig(preset="fast", scan_max_edge=1600)
    result = inspect_image(path, config)
    bundle = result.bundle
    asset = bundle["asset"]
    assert asset["source_width"] == width
    assert asset["source_height"] == height
    assert asset["preview_applied"] is True
    assert max(asset["working_width"], asset["working_height"]) <= 1600
    assert asset["working_scale"] < 1.0
    assert bundle["preprocessing"]["preset"] == "fast"
    assert validate_evidence_completeness(bundle)["complete"] is True
    assert bundle["processing_timestamps"]["total_ms"] > 0
    assert bundle["segmentation"]["area_pixels"] > 0
    assert bundle["anomalies"]["summary"]["candidate_count"] >= 1


def test_scan_accepts_long_edge_above_previous_limit(tmp_path: Path):
    width, height = 13000, 48
    image = np.full((height, width, 3), 180, dtype=np.uint8)
    image[:, width // 2 - 2 : width // 2 + 2] = 20
    path = tmp_path / "wide_13000x48.png"
    Image.fromarray(image, mode="RGB").save(path)
    result = inspect_image(path, InspectionConfig(preset="fast", scan_max_edge=4096))
    assert result.bundle["asset"]["source_width"] == width
    assert result.bundle["asset"]["source_height"] == height
    assert max(result.bundle["asset"]["working_width"], result.bundle["asset"]["working_height"]) <= 4096


def test_license_qualification_allowlist_and_runtime_checks():
    assert classify_license("CC BY-SA 4.0")[0] == "cc_by"
    assert classify_license("CC0")[0] == "cc0"
    assert classify_license("Public domain")[0] == "public_domain"
    assert classify_license("CC BY-NC 4.0")[0] == "forbidden"
    assert classify_license("CC BY-ND 4.0")[0] == "forbidden"
    assert classify_license("All rights reserved")[0] == "unknown"
    good = qualify_image_license({"license_short_name": "CC BY 4.0", "license_url": "https://creativecommons.org/licenses/by/4.0/"}, source="wikimedia")
    assert good["qualified"] is True
    assert good["allowlist_version"] == ALLOWLIST_VERSION
    assert good["reason"] == "cc_by_family_version_4.0_allowlisted"
    conflict = qualify_image_license({"license_short_name": "CC BY 4.0", "license_url": "https://creativecommons.org/licenses/by-nc/4.0/"}, source="wikimedia")
    assert conflict["qualified"] is False
    assert conflict["reason"] == "license_url_forbidden"
    wrong_url = qualify_image_license({"license_short_name": "CC BY 4.0", "license_url": "https://example.org/terms"}, source="wikimedia")
    assert wrong_url["qualified"] is False
    nc = qualify_image_license({"license_short_name": "CC BY-NC-SA 3.0", "license_url": ""}, source="wikimedia")
    assert nc["qualified"] is False
    picsum = qualify_image_license({"license_short_name": "Unsplash License (Lorem Picsum)", "license_url": "https://unsplash.com/license"}, source="picsum")
    assert picsum["qualified"] is True
    assert picsum["license_class"] == "unsplash_lorem_picsum"
    unknown_picsum = qualify_image_license({"license_short_name": "All rights reserved"}, source="picsum")
    assert unknown_picsum["qualified"] is False
