from __future__ import annotations

import json
from pathlib import Path

import pytest
from tests.conftest import make_calibration_payload

from skerry6.cli import main
from skerry6.config.settings import InspectionConfig, TilingSettings
from skerry6.runtime.backends import probe_backends
from skerry6.runtime.batching import backpressure_plan, bounded_batches, run_bounded
from skerry6.runtime.device import device_report, select_device
from skerry6.runtime.memory import MemoryBudget, decoded_image_bytes, estimate_tiled_peak_bytes
from skerry6.runtime.native import (
    active_tiling_backend,
    native_available,
    native_box_iou,
    native_decode_rle,
    native_encode_rle,
    native_plan_tiles,
)
from skerry6.utils.errors import ResourceLimitError
from skerry6.utils.logging import StructuredLogger
from skerry6.utils.paths import ensure_local_file, redact_path
from skerry6.utils.versions import minimum_python_ok, runtime_versions


def test_bounded_batches_and_runner():
    batches = list(bounded_batches(iter(range(7)), batch_size=3, max_queue=2))
    assert [len(b) for b in batches] == [3, 3, 1]
    assert run_bounded([1, 2, 3], lambda x: x * 2, batch_size=2) == [2, 4, 6]
    plan = backpressure_plan(10, 4, 2)
    assert plan["batch_count"] == 3
    with pytest.raises(ValueError):
        list(bounded_batches(iter([]), 0))
    with pytest.raises(ValueError):
        backpressure_plan(-1, 1, 1)


def test_memory_budget():
    assert decoded_image_bytes(10, 10, 3, 1) == 300
    assert estimate_tiled_peak_bytes(100, 100, 64) > 0
    budget = MemoryBudget(max_decoded_bytes=100, max_working_bytes=1000)
    budget.check(500, "frame")
    with pytest.raises(ResourceLimitError):
        budget.check(5000, "frame")


def test_device_and_backends():
    assert select_device("cpu") == "cpu"
    assert select_device("auto") in ("cpu", "cuda")
    assert device_report("cpu")["selected"] == "cpu"
    caps = probe_backends()
    assert caps["numpy"]["available"] is True
    assert caps["active_tiling_backend"] in ("python", "rust")
    assert caps["cpp"]["available"] is True
    assert caps["active_boxindex_backend"] == "cpp"
    assert caps["active_tracker_backend"] == "cpp"


def test_native_bridge_parity_when_available():
    assert active_tiling_backend() in ("python", "rust")
    if not native_available():
        assert native_plan_tiles(100, 100, 64, 8, 4) is None
        return
    assert native_plan_tiles(1000, 700, 640, 64, 16) == [(0, 0, 0, 640, 640), (1, 360, 0, 640, 640), (2, 0, 60, 640, 640), (3, 360, 60, 640, 640)]
    assert native_box_iou((0.0, 0.0, 10.0, 10.0), (0.0, 0.0, 10.0, 10.0)) == pytest.approx(1.0)
    mask = [True, False, True, True, False]
    counts = native_encode_rle(mask)
    assert native_decode_rle(counts, len(mask)) == mask


def test_structured_logger_redacts_nothing_sensitive(tmp_path: Path):
    stream = open(tmp_path / "log.jsonl", "w", encoding="utf-8")
    logger = StructuredLogger(stream=stream, level="debug")
    with logger.stage("decode", asset_id="abc"):
        logger.info("loaded", bytes=10)
    stream.close()
    lines = [json.loads(line) for line in (tmp_path / "log.jsonl").read_text(encoding="utf-8").splitlines()]
    assert lines[0]["event"] == "loaded"
    assert lines[1]["stage"] == "decode"
    assert lines[1]["status"] == "ok"


def test_paths_and_versions(tmp_path: Path):
    file_path = tmp_path / "a.txt"
    file_path.write_text("x", encoding="utf-8")
    assert ensure_local_file(file_path) == file_path.resolve()
    with pytest.raises(Exception):
        ensure_local_file(tmp_path / "missing.txt")
    assert redact_path(file_path) == "a.txt"
    assert minimum_python_ok() is True
    versions = runtime_versions()
    assert versions["skerry6"] == "0.2.24"
    assert versions["python"]


def test_config_validation():
    with pytest.raises(Exception):
        TilingSettings(tile_size=64, overlap=64)
    config = InspectionConfig()
    assert config.tiling.tile_size == 640
    with pytest.raises(Exception):
        InspectionConfig(unknown=True)


def test_cli_version_and_help(capsys):
    with pytest.raises(SystemExit) as exit_info:
        main(["--version"])
    assert exit_info.value.code == 0
    captured = capsys.readouterr()
    assert "0.2.24" in captured.out
    with pytest.raises(SystemExit):
        main(["--help"])


def test_cli_inspect_quality_and_exit_codes(crack_png, tmp_path: Path, capsys):
    rc = main(["--json", "inspect", "image", str(crack_png), "--output", str(tmp_path / "out.json")])
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["software_version"] == "0.2.24"
    assert payload["schema_version"] == "1.0.0"
    assert (tmp_path / "out.json").exists()
    rc = main(["--json", "quality", "image", str(crack_png)])
    assert rc == 0
    quality = json.loads(capsys.readouterr().out)
    assert quality["quality"]["status"] in ("ok", "flagged")
    rc = main(["--json", "inspect", "image", str(tmp_path / "missing.png")])
    assert rc == 2
    error = json.loads(capsys.readouterr().out)
    assert error["code"] == "SKERRY_INPUT_INVALID"
    rc = main(["--json", "system", "info"])
    assert rc == 0
    info = json.loads(capsys.readouterr().out)
    assert info["milestone"] == "01.0 BETA"


def test_cli_calibrate_validate(crack_png, tmp_path: Path, capsys):
    cal = tmp_path / "calibration.json"
    cal.write_text(json.dumps(make_calibration_payload()), encoding="utf-8")
    assert main(["--json", "calibrate", "validate", str(cal)]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["metric_eligible"] is True
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps({"calibration_id": "x"}), encoding="utf-8")
    assert main(["--json", "calibrate", "validate", str(bad)]) == 3
    assert json.loads(capsys.readouterr().out)["code"] == "SKERRY_CALIBRATION_INVALID"


def test_cli_dataset_and_model_commands(tmp_path: Path, capsys):
    from skerry6.evidence.hashing import sha256_bytes

    card = {
        "dataset_id": "mvtec_ad",
        "display_name": "MVTec AD",
        "publisher": "MVTec",
        "source_url": "https://www.mvtec.com/research-teaching/datasets/mvtec-ad",
        "license_id": "CC-BY-NC-SA-4.0",
        "commercial_use": "prohibited",
        "privacy_review": "completed",
    }
    path = tmp_path / "card.json"
    path.write_text(json.dumps(card), encoding="utf-8")
    assert main(["--json", "dataset", "validate", str(path)]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["commercial_eligible"] is False
    assert "noncommercial_license_detected" in report["issues"]
    assert main(["--json", "model", "list"]) == 0
    assert "models" in json.loads(capsys.readouterr().out)
    manifest = {
        "model_id": "m1",
        "model_version": "1.0.0",
        "architecture_family": "rf-detr",
        "weight_sha256": sha256_bytes(b"x"),
        "code_license": "Apache-2.0",
        "weight_license": "Apache-2.0",
        "commercial_status": "approved",
        "input_height": 640,
        "input_width": 640,
    }
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    assert main(["--json", "model", "verify", str(manifest_path)]) == 5


def test_cli_evaluate_and_benchmark_and_export(tmp_path: Path, crack_png, capsys):
    det_config = {
        "predictions": [{"image_id": "a", "class_id": 0, "box": [0, 0, 10, 10], "score": 0.9}],
        "ground_truth": [{"image_id": "a", "class_id": 0, "box": [0, 0, 10, 10]}],
        "report_path": str(tmp_path / "det_report.json"),
    }
    det_path = tmp_path / "det.json"
    det_path.write_text(json.dumps(det_config), encoding="utf-8")
    assert main(["--json", "evaluate", "detection", str(det_path)]) == 0
    assert json.loads(capsys.readouterr().out)["metrics"]["mAP"] == 1.0
    seg_config = {"prediction": [[True, False], [False, False]], "target": [[True, False], [False, False]]}
    seg_path = tmp_path / "seg.json"
    seg_path.write_text(json.dumps(seg_config), encoding="utf-8")
    assert main(["--json", "evaluate", "segmentation", str(seg_path)]) == 0
    assert json.loads(capsys.readouterr().out)["metrics"]["dice"] == 1.0
    bench_config = {"image": str(crack_png), "iterations": 2, "warmup": 0, "report_path": str(tmp_path / "bench.json")}
    bench_path = tmp_path / "bench.json"
    bench_path.write_text(json.dumps(bench_config), encoding="utf-8")
    assert main(["--json", "benchmark", "inference", str(bench_path)]) == 0
    bench = json.loads(capsys.readouterr().out)
    assert bench["p95_ms"] >= bench["p50_ms"]
    assert bench["verified_target_200ms"] is False
    bundle_path = tmp_path / "bundle.json"
    assert main(["inspect", "image", str(crack_png), "--output", str(bundle_path)]) == 0
    capsys.readouterr()
    out_json = tmp_path / "copy.json"
    assert main(["--json", "evidence", "export", str(bundle_path), "--output", str(out_json)]) == 0
    assert json.loads(capsys.readouterr().out)["format"] == "json"
    assert main(["--json", "export", "evidence", str(bundle_path), "--output", str(tmp_path / "geo.json")]) == 7
    assert json.loads(capsys.readouterr().out)["code"] == "SKERRY_EVIDENCE_INVALID"
