from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from skerry6.datasets.annotations import validate_coco_detection
from skerry6.datasets.integrity import (
    average_hash,
    exact_duplicate_groups,
    hamming_distance,
    near_duplicate_pairs,
    summarize_integrity,
)
from skerry6.datasets.manifests import (
    assert_commercial_training_allowed,
    is_noncommercial_license,
    validate_dataset_card,
)
from skerry6.datasets.splits import assert_no_leakage, validate_grouped_split
from skerry6.evaluation.calibrationmetrics import expected_calibration_error, selective_risk
from skerry6.evaluation.detectionmetrics import (
    BoxRecord,
    confusion_counts,
    evaluate_detection,
    false_positives_per_image,
)
from skerry6.evaluation.generalization import (
    domain_gap,
    stratified_segmentation_report,
    worst_group,
)
from skerry6.evaluation.reports import build_evaluation_report, write_report
from skerry6.evaluation.segmentationmetrics import (
    boundary_f1,
    dice_score,
    evaluate_segmentation,
    iou_score,
)
from skerry6.utils.errors import DatasetError, EvidenceError


def card_payload(**overrides):
    payload = {
        "dataset_id": "ozgenel_concrete_crack",
        "display_name": "Concrete Crack Segmentation Dataset",
        "publisher": "Mendeley Data",
        "source_url": "https://data.mendeley.com/datasets/jwsn7tfbrp/1",
        "doi": "10.17632/jwsn7tfbrp.1",
        "version": "1",
        "retrieval_date": "2026-12-29",
        "license_id": "CC-BY-4.0",
        "commercial_use": "approved",
        "redistribution": "attribution_required",
        "attribution": "Ozgenel, C. F. (2019)",
        "privacy_review": "completed",
    }
    payload.update(overrides)
    return payload


def test_dataset_card_validation():
    report = validate_dataset_card(card_payload())
    assert report["commercial_eligible"] is True
    assert report["issues"] == []


def test_noncommercial_dataset_is_rejected():
    report = validate_dataset_card(card_payload(license_id="CC-BY-NC-SA-4.0", commercial_use="prohibited"))
    assert report["commercial_eligible"] is False
    assert "noncommercial_license_detected" in report["issues"]
    with pytest.raises(DatasetError):
        assert_commercial_training_allowed(card_payload(license_id="CC-BY-NC-4.0", commercial_use="approved"))
    assert is_noncommercial_license("CC-BY-NC-SA-4.0") is True
    assert is_noncommercial_license("CC-BY-4.0") is False


def test_dataset_card_missing_fields_raise():
    with pytest.raises(DatasetError):
        validate_dataset_card({"dataset_id": "x"})


def test_grouped_split_detects_leakage():
    records = [
        {"id": "1", "split": "train", "group": "site_a"},
        {"id": "2", "split": "train", "group": "site_b"},
        {"id": "3", "split": "validation", "group": "site_c"},
        {"id": "4", "split": "test", "group": "site_d"},
    ]
    report = validate_grouped_split(records)
    assert report["valid"] is True
    assert report["empty_splits"] == []
    assert_no_leakage(records)
    leaky = records + [{"id": "5", "split": "test", "group": "site_a"}]
    assert validate_grouped_split(leaky)["leaking_groups"] == ["site_a"]
    with pytest.raises(DatasetError):
        assert_no_leakage(leaky)


def test_grouped_split_errors():
    with pytest.raises(DatasetError):
        validate_grouped_split([])
    with pytest.raises(DatasetError):
        validate_grouped_split([{"id": "1", "split": "train", "group": "g"}, {"id": "1", "split": "test", "group": "g"}])
    with pytest.raises(DatasetError):
        validate_grouped_split([{"id": "1", "split": "holdout", "group": "g"}])
    with pytest.raises(DatasetError):
        validate_grouped_split([{"id": "1", "split": "train", "group": ""}])


def test_integrity_duplicates(tmp_path: Path):
    base = np.zeros((64, 64, 3), dtype=np.uint8)
    base[10:40, 10:40] = 200
    a = tmp_path / "a.png"
    b = tmp_path / "b.png"
    c = tmp_path / "c.png"
    d = tmp_path / "d.png"
    Image.fromarray(base).save(a)
    Image.fromarray(base).save(b)
    noisy = np.clip(base.astype(np.int16) + np.random.default_rng(1).integers(0, 3, base.shape), 0, 255).astype(np.uint8)
    Image.fromarray(noisy).save(c)
    other = np.full((64, 64, 3), 30, dtype=np.uint8)
    Image.fromarray(other).save(d)
    groups = exact_duplicate_groups([a, b, c, d])
    assert ["a.png", "b.png"] in groups
    assert hamming_distance(average_hash(a), average_hash(a)) == 0
    pairs = near_duplicate_pairs([a, c, d], max_distance=6)
    assert any({p["a"], p["b"]} == {"a.png", "c.png"} for p in pairs)
    summary = summarize_integrity([a, b, d])
    assert summary["clean"] is False
    assert summary["image_count"] == 3


def test_coco_annotation_validation():
    payload = {
        "images": [{"id": 1, "width": 100, "height": 100}],
        "categories": [{"id": 1, "name": "crack_candidate"}],
        "annotations": [
            {"id": 1, "image_id": 1, "category_id": 1, "bbox": [10, 10, 20, 20]},
            {"id": 2, "image_id": 1, "category_id": 1, "bbox": [95, 10, 20, 20]},
            {"id": 3, "image_id": 9, "category_id": 1, "bbox": [0, 0, 5, 5]},
            {"id": 4, "image_id": 1, "category_id": 7, "bbox": [0, 0, 5, 5]},
            {"id": 5, "image_id": 1, "category_id": 1, "bbox": [0, 0, -5, 5]},
        ],
    }
    report = validate_coco_detection(payload)
    assert report["valid"] is False
    reasons = sorted(item["reason"] for item in report["invalid"])
    assert reasons == ["bbox_non_positive", "bbox_out_of_bounds", "unknown_category_id", "unknown_image_id"]
    with pytest.raises(DatasetError):
        validate_coco_detection({"images": []})


def test_detection_metrics_perfect_and_miss():
    gts = [BoxRecord("img1", 0, (0.0, 0.0, 10.0, 10.0)), BoxRecord("img1", 0, (20.0, 20.0, 30.0, 30.0)), BoxRecord("img2", 0, (5.0, 5.0, 15.0, 15.0))]
    preds = [BoxRecord("img1", 0, (0.0, 0.0, 10.0, 10.0), 0.9), BoxRecord("img1", 0, (20.0, 20.0, 30.0, 30.0), 0.8), BoxRecord("img2", 0, (5.0, 5.0, 15.0, 15.0), 0.7)]
    perfect = evaluate_detection(preds, gts, iou_thresholds=(0.5, 0.75))
    assert perfect["mAP"] == pytest.approx(1.0)
    assert perfect["per_class"]["class_0@iou0.50"]["recall"] == pytest.approx(1.0)
    empty = evaluate_detection([], gts, iou_thresholds=(0.5,))
    assert empty["mAP"] == pytest.approx(0.0)
    partial = evaluate_detection(preds[:2], gts, iou_thresholds=(0.5,))
    assert partial["per_class"]["class_0@iou0.50"]["recall"] == pytest.approx(2 / 3, rel=1e-4)
    expected_ap = sum(1.0 for point in np.linspace(0.0, 1.0, 101) if point <= 2 / 3 + 1e-12) / 101.0
    assert partial["mAP"] == pytest.approx(expected_ap, rel=1e-4)


def test_detection_metrics_false_positives_and_confusion():
    gts = [BoxRecord("img1", 0, (0.0, 0.0, 10.0, 10.0))]
    preds = [BoxRecord("img1", 0, (0.0, 0.0, 10.0, 10.0), 0.9), BoxRecord("img1", 0, (50.0, 50.0, 60.0, 60.0), 0.5)]
    assert false_positives_per_image(preds, gts) == 1.0
    matrix = confusion_counts(preds, gts)
    assert matrix["0"]["0"] == 1
    assert matrix["-1"]["0"] == 1


def test_segmentation_metrics():
    target = np.zeros((50, 50), dtype=bool)
    target[10:40, 20:23] = True
    assert dice_score(target, target) == pytest.approx(1.0)
    assert iou_score(target, target) == pytest.approx(1.0)
    assert boundary_f1(target, target) == pytest.approx(1.0)
    assert boundary_f1(np.zeros((50, 50), dtype=bool), target) == 0.0
    assert boundary_f1(np.zeros((50, 50), dtype=bool), np.zeros((50, 50), dtype=bool)) == 1.0
    shifted = np.roll(target, 1, axis=1)
    assert dice_score(shifted, target) < 1.0
    report = evaluate_segmentation(shifted, target, tolerance=1)
    assert report["boundary_f1"] > 0.5
    assert report["false_positives_per_megapixel"] > 0
    with pytest.raises(ValueError):
        dice_score(np.zeros((4, 5), dtype=bool), np.zeros((4, 4), dtype=bool))


def test_calibration_metrics():
    result = expected_calibration_error([0.9, 0.9, 0.1, 0.1], [True, True, False, False], bins=10)
    assert result["ece"] == pytest.approx(0.1)
    assert result["sample_count"] == 4
    bad = expected_calibration_error([0.9, 0.9], [False, False])
    assert bad["ece"] == pytest.approx(0.9)
    assert expected_calibration_error([], [])["ece"] == 0.0
    risk = selective_risk([0.9, 0.2, 0.8, 0.1], [True, False, False, False], 0.5)
    assert risk["coverage_achieved"] == 0.5
    assert risk["risk"] == pytest.approx(0.5)
    with pytest.raises(ValueError):
        selective_risk([0.5], [True], 0.0)


def test_generalization_report():
    target = np.zeros((20, 20), dtype=bool)
    target[5:15, 5:7] = True
    samples = [
        {"prediction": target, "target": target, "site": "site_a"},
        {"prediction": np.zeros((20, 20), dtype=bool), "target": target, "site": "site_b"},
    ]
    report = stratified_segmentation_report(samples, "site")
    assert report["strata"]["site_a"]["mean_dice"] == pytest.approx(1.0)
    assert report["strata"]["site_b"]["mean_dice"] == 0.0
    assert worst_group(report)["stratum"] == "site_b"
    gap = domain_gap(report, "site_a")
    assert gap["max_gap"] == pytest.approx(1.0)
    with pytest.raises(ValueError):
        stratified_segmentation_report([{"prediction": target}], "site")
    with pytest.raises(ValueError):
        domain_gap(report, "absent")


def test_evaluation_report(tmp_path: Path):
    report = build_evaluation_report("segmentation", {"dice": 0.9}, dataset_id="d")
    assert len(report["report_digest"]) == 64
    write_report(report, str(tmp_path / "report.json"))
    assert (tmp_path / "report.json").exists()
    with pytest.raises(EvidenceError):
        build_evaluation_report("unknown", {})
    with pytest.raises(EvidenceError):
        write_report({"metrics": {}}, str(tmp_path / "bad.json"))
