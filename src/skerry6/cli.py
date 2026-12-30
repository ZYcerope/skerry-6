from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

from skerry6.config.settings import InspectionConfig
from skerry6.datasets.manifests import validate_dataset_card
from skerry6.evaluation.detectionmetrics import BoxRecord, evaluate_detection
from skerry6.evaluation.reports import build_evaluation_report
from skerry6.evaluation.segmentationmetrics import evaluate_segmentation
from skerry6.evidence.export import bundle_to_geojson, export_bundle
from skerry6.evidence.hashing import sha256_file
from skerry6.io.imageinput import load_image
from skerry6.models.registry import ModelRegistry
from skerry6.pipeline.runner import inspect_image, inspect_video
from skerry6.processing.framequality import assess_frame_quality
from skerry6.runtime.accelerators import probe_accelerators
from skerry6.runtime.backends import probe_backends
from skerry6.tracking.tracker import TrackerConfig
from skerry6.utils.errors import SkerryError
from skerry6.utils.versions import runtime_versions
from skerry6.version import PRODUCT_MILESTONE, __version__


def _print_json(payload: Any) -> None:
    sys.stdout.write(json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False) + "\n")


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="skerry6", description="Camera-first computer vision and geospatial evidence engine.")
    parser.add_argument("--version", action="version", version=f"skerry6 {__version__} ({PRODUCT_MILESTONE})")
    parser.add_argument("--json", action="store_true", help="emit machine-readable JSON on stdout")
    sub = parser.add_subparsers(dest="command")

    inspect_parser = sub.add_parser("inspect", help="inspect an image or video")
    inspect_sub = inspect_parser.add_subparsers(dest="inspect_kind")
    image_parser = inspect_sub.add_parser("image", help="inspect one image")
    image_parser.add_argument("path")
    image_parser.add_argument("--output", default=None)
    image_parser.add_argument("--task", choices=("object_detection", "surface_segmentation", "quality_only"), default="surface_segmentation")
    image_parser.add_argument("--backend", choices=("reference", "rfdetr"), default="reference")
    image_parser.add_argument("--preset", choices=("fast", "balanced", "full"), default="balanced")
    image_parser.add_argument("--scan-max-edge", type=int, default=1600)
    image_parser.add_argument("--tile-size", type=int, default=640)
    image_parser.add_argument("--overlap", type=int, default=96)
    video_parser = inspect_sub.add_parser("video", help="inspect bounded video frames")
    video_parser.add_argument("path")
    video_parser.add_argument("--stride", type=int, default=1)
    video_parser.add_argument("--max-frames", type=int, default=25)
    video_parser.add_argument("--output-dir", default=None)
    video_parser.add_argument("--tracking", action=argparse.BooleanOptionalAction, default=True)
    video_parser.add_argument("--tracker-index", choices=("native", "grid", "brute"), default="native")
    video_parser.add_argument("--iou-threshold", type=float, default=0.3)
    video_parser.add_argument("--min-hits", type=int, default=2)
    video_parser.add_argument("--max-misses", type=int, default=2)

    live_parser = sub.add_parser("live", help="run live camera detection and tracking")
    live_parser.add_argument("source")
    live_parser.add_argument("--output-dir", required=True)
    live_parser.add_argument("--max-frames", type=int, default=25)
    live_parser.add_argument("--stride", type=int, default=1)
    live_parser.add_argument("--fps", type=float, default=30.0)
    live_parser.add_argument("--task", choices=("object_detection", "surface_segmentation", "quality_only"), default="object_detection")
    live_parser.add_argument("--backend", choices=("reference", "rfdetr"), default="reference")
    live_parser.add_argument("--preset", choices=("fast", "balanced", "full"), default="fast")
    live_parser.add_argument("--scan-max-edge", type=int, default=1600)
    live_parser.add_argument("--prediction-steps", type=int, default=3)
    live_parser.add_argument("--tracker-index", choices=("native", "grid", "brute"), default="native")
    live_parser.add_argument("--iou-threshold", type=float, default=0.3)
    live_parser.add_argument("--min-hits", type=int, default=2)
    live_parser.add_argument("--max-misses", type=int, default=2)

    quality_parser = sub.add_parser("quality", help="assess image quality")
    quality_sub = quality_parser.add_subparsers(dest="quality_kind")
    quality_image = quality_sub.add_parser("image", help="quality report for one image")
    quality_image.add_argument("path")

    calibrate_parser = sub.add_parser("calibrate", help="camera calibration utilities")
    calibrate_sub = calibrate_parser.add_subparsers(dest="calibrate_kind")
    calibrate_validate = calibrate_sub.add_parser("validate", help="validate a calibration record")
    calibrate_validate.add_argument("file")

    model_parser = sub.add_parser("model", help="model registry utilities")
    model_sub = model_parser.add_subparsers(dest="model_kind")
    model_sub.add_parser("list", help="list registered models")
    model_verify = model_sub.add_parser("verify", help="verify a model manifest and weight digest")
    model_verify.add_argument("manifest")

    dataset_parser = sub.add_parser("dataset", help="dataset governance utilities")
    dataset_sub = dataset_parser.add_subparsers(dest="dataset_kind")
    dataset_validate = dataset_sub.add_parser("validate", help="validate a dataset card")
    dataset_validate.add_argument("manifest")

    evaluate_parser = sub.add_parser("evaluate", help="evaluation metrics")
    evaluate_sub = evaluate_parser.add_subparsers(dest="evaluate_kind")
    eval_det = evaluate_sub.add_parser("detection", help="evaluate detection predictions from JSON")
    eval_det.add_argument("config")
    eval_seg = evaluate_sub.add_parser("segmentation", help="evaluate a segmentation mask from JSON")
    eval_seg.add_argument("config")

    train_parser = sub.add_parser("train", help="train the compact U-Net segmentation baseline")
    train_parser.add_argument("config", help="JSON training configuration")

    benchmark_parser = sub.add_parser("benchmark", help="benchmark utilities")
    benchmark_sub = benchmark_parser.add_subparsers(dest="benchmark_kind")
    bench_inf = benchmark_sub.add_parser("inference", help="measure single-image pipeline latency")
    bench_inf.add_argument("config")

    evidence_parser = sub.add_parser("evidence", help="evidence export utilities")
    evidence_sub = evidence_parser.add_subparsers(dest="evidence_kind")
    evidence_export = evidence_sub.add_parser("export", help="re-export a stored evidence bundle")
    evidence_export.add_argument("manifest")
    evidence_export.add_argument("--format", choices=("json", "geojson"), default="json")
    evidence_export.add_argument("--output", required=True)

    export_parser = sub.add_parser("export", help="export helpers")
    export_sub = export_parser.add_subparsers(dest="export_kind")
    export_evidence = export_sub.add_parser("evidence", help="convert evidence to geojson")
    export_evidence.add_argument("manifest")
    export_evidence.add_argument("--format", choices=("geojson",), default="geojson")
    export_evidence.add_argument("--output", required=True)

    system_parser = sub.add_parser("system", help="runtime information")
    system_sub = system_parser.add_subparsers(dest="system_kind")
    system_sub.add_parser("info", help="show runtime versions and capabilities")

    return parser


def _calibration_validate(path: str, as_json: bool) -> int:
    from skerry6.camera.calibration import validate_calibration_payload

    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    report = validate_calibration_payload(payload)
    report["file_sha256"] = sha256_file(path)
    if as_json:
        _print_json(report)
    else:
        print(f"calibration {report['calibration_id']}: schema_valid={report['schema_valid']} metric_eligible={report['metric_eligible']}")
        for issue in report["issues"]:
            print(f"  issue: {issue}")
    return 0


def _model_list(as_json: bool) -> int:
    registry = ModelRegistry()
    models = registry.list_models()
    if as_json:
        _print_json({"models": models, "cache_dir": str(registry.cache_dir)})
    else:
        if not models:
            print("no models registered")
        for entry in models:
            print(f"{entry['model_id']} {entry['model_version']} license={entry['weight_license']} status={entry['commercial_status']} weights={entry['weight_present']}")
    return 0


def _model_verify(path: str, as_json: bool) -> int:
    report = ModelRegistry().verify(path)
    if as_json:
        _print_json(report)
    else:
        print(f"model {report['model_id']}: digest_match={report['digest_match']} commercial_eligible={report['commercial_eligible']}")
    return 0


def _dataset_validate(path: str, as_json: bool) -> int:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    report = validate_dataset_card(payload)
    if as_json:
        _print_json(report)
    else:
        print(f"dataset {report['dataset_id']}: commercial_eligible={report['commercial_eligible']} license={report['license_id']}")
        for issue in report["issues"]:
            print(f"  issue: {issue}")
    return 0 if report["commercial_eligible"] or not as_json else 0


def _evaluate_detection(path: str, as_json: bool) -> int:
    config = json.loads(Path(path).read_text(encoding="utf-8"))
    predictions = [BoxRecord(item["image_id"], int(item["class_id"]), tuple(item["box"]), float(item.get("score", 1.0))) for item in config.get("predictions", [])]
    ground_truth = [BoxRecord(item["image_id"], int(item["class_id"]), tuple(item["box"]), 1.0) for item in config.get("ground_truth", [])]
    thresholds = tuple(float(t) for t in config.get("iou_thresholds", [0.5, 0.75]))
    metrics = evaluate_detection(predictions, ground_truth, iou_thresholds=thresholds)
    report = build_evaluation_report("detection", metrics, dataset_id=config.get("dataset_id"), split_manifest_hash=config.get("split_manifest_hash"))
    if as_json:
        _print_json(report)
    else:
        print(f"detection mAP={report['metrics']['mAP']} images={report['metrics']['image_count']}")
    if config.get("report_path"):
        from skerry6.evaluation.reports import write_report

        write_report(report, config["report_path"])
    return 0


def _evaluate_segmentation(path: str, as_json: bool) -> int:
    import numpy as np

    config = json.loads(Path(path).read_text(encoding="utf-8"))
    prediction = np.asarray(config["prediction"], dtype=bool)
    target = np.asarray(config["target"], dtype=bool)
    metrics = evaluate_segmentation(prediction, target, int(config.get("boundary_tolerance", 1)))
    report = build_evaluation_report("segmentation", metrics, dataset_id=config.get("dataset_id"), split_manifest_hash=config.get("split_manifest_hash"))
    if as_json:
        _print_json(report)
    else:
        print(f"segmentation dice={report['metrics']['dice']} iou={report['metrics']['iou']} boundary_f1={report['metrics']['boundary_f1']}")
    if config.get("report_path"):
        from skerry6.evaluation.reports import write_report

        write_report(report, config["report_path"])
    return 0


def _train(path: str, as_json: bool) -> int:
    import json
    from pathlib import Path

    from torch.utils.data import DataLoader

    from skerry6.models.unetbaseline import build_compact_unet
    from skerry6.training import ImageMaskDataset, Trainer, TrainingConfig, load_image_mask_pairs

    config = json.loads(Path(path).read_text(encoding="utf-8"))
    image_dir = config["image_dir"]
    mask_dir = config["mask_dir"]
    output_dir = Path(config.get("output_dir", "training_output"))
    output_dir.mkdir(parents=True, exist_ok=True)
    image_paths, mask_paths = load_image_mask_pairs(image_dir, mask_dir)
    image_size = config.get("image_size")
    mean = tuple(config.get("normalize_mean", (0.485, 0.456, 0.406)))
    std = tuple(config.get("normalize_std", (0.229, 0.224, 0.225)))
    dataset = ImageMaskDataset(image_paths, mask_paths, image_size=image_size, normalize_mean=mean, normalize_std=std)
    batch_size = int(config.get("batch_size", 4))
    loader: Any = DataLoader(dataset, batch_size=batch_size, shuffle=True, num_workers=int(config.get("num_workers", 0)))
    val_loader: Any = None
    if config.get("val_image_dir") and config.get("val_mask_dir"):
        v_images, v_masks = load_image_mask_pairs(config["val_image_dir"], config["val_mask_dir"])
        val_dataset = ImageMaskDataset(v_images, v_masks, image_size=image_size, normalize_mean=mean, normalize_std=std)
        val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=int(config.get("num_workers", 0)))
    training_config = TrainingConfig(
        epochs=int(config.get("epochs", 10)),
        batch_size=batch_size,
        learning_rate=float(config.get("learning_rate", 1e-3)),
        weight_decay=float(config.get("weight_decay", 1e-4)),
        device=str(config.get("device", "auto")),
        mixed_precision=bool(config.get("mixed_precision", True)),
        grad_clip=config.get("grad_clip", 1.0),
        seed=int(config.get("seed", 42)),
        checkpoint_dir=str(output_dir),
        image_size=image_size,
    )
    model = build_compact_unet(base_channels=int(config.get("base_channels", 16)))
    trainer = Trainer(model, training_config)
    history = trainer.fit(loader, val_loader=val_loader, epochs=training_config.epochs)
    final_path = output_dir / "model_final.pt"
    trainer.save_checkpoint(final_path)
    report = {"status": "completed", "epochs": training_config.epochs, "samples": len(dataset), "checkpoint": str(final_path), "history": history}
    if as_json:
        _print_json(report)
    else:
        print(f"training completed: {len(dataset)} samples, {training_config.epochs} epochs, checkpoint={final_path}")
    return 0


def _benchmark_inference(path: str, as_json: bool) -> int:
    config = json.loads(Path(path).read_text(encoding="utf-8"))
    image_path = config["image"]
    iterations = int(config.get("iterations", 5))
    warmup = int(config.get("warmup", 1))
    if iterations <= 0 or warmup < 0:
        raise SkerryError("benchmark iterations must be positive", stage="benchmark")
    cfg = InspectionConfig(**(config.get("config", {})))
    timings: list[float] = []
    for _ in range(warmup):
        inspect_image(image_path, cfg)
    for _ in range(iterations):
        started = time.perf_counter()
        result = inspect_image(image_path, cfg)
        timings.append((time.perf_counter() - started) * 1000.0)
    ordered = sorted(timings)
    def percentile(p: float) -> float:
        index = min(len(ordered) - 1, max(0, int(round((p / 100.0) * (len(ordered) - 1)))))
        return round(ordered[index], 4)
    report = {
        "software_version": __version__,
        "benchmark": "single_image_pipeline_latency",
        "benchmark_description": "Single-image reference inspection latency measured by the CLI benchmark command",
        "benchmark_class": "full_inspection_path_cpu",
        "image": Path(image_path).name,
        "image_sha256": sha256_file(image_path),
        "task": cfg.task,
        "backend": cfg.backend,
        "tile_config": cfg.tiling.model_dump(),
        "iterations": iterations,
        "warmup": warmup,
        "batch_size": 1,
        "timings_ms": [round(t, 4) for t in timings],
        "p50_ms": percentile(50),
        "p90_ms": percentile(90),
        "p95_ms": percentile(95),
        "p99_ms": percentile(99),
        "min_ms": round(ordered[0], 4),
        "max_ms": round(ordered[-1], 4),
        "mean_ms": round(sum(ordered) / len(ordered), 4),
        "throughput_fps": round(1000.0 / (sum(ordered) / len(ordered)), 4),
        "runtime": runtime_versions(),
        "backends": probe_backends(),
        "hardware": config.get("hardware", {}),
        "verified_target_200ms": False,
        "note": "report is valid only for the named machine and workload; see docs/performance.md",
        "last_stage_timings_ms": result.bundle["processing_timestamps"]["stage_timings_ms"],
    }
    if as_json:
        _print_json(report)
    else:
        print(f"p50={report['p50_ms']}ms p95={report['p95_ms']}ms mean={report['mean_ms']}ms iterations={iterations}")
    if config.get("report_path"):
        from skerry6.evidence.export import atomic_write_json

        atomic_write_json(config["report_path"], report)
    return 0


def _evidence_export(path: str, output: str, fmt: str, as_json: bool) -> int:
    bundle = json.loads(Path(path).read_text(encoding="utf-8"))
    if fmt == "geojson":
        payload = bundle_to_geojson(bundle)
        from skerry6.evidence.export import atomic_write_json

        atomic_write_json(output, payload)
        summary = {"output": output, "format": "geojson", "feature_count": len(payload["features"])}
    else:
        export_bundle(bundle, output)
        summary = {"output": output, "format": "json", "bundle_id": bundle.get("bundle_id")}
    if as_json:
        _print_json(summary)
    else:
        print(json.dumps(summary, sort_keys=True))
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    as_json = bool(getattr(args, "json", False))
    try:
        if args.command == "inspect" and args.inspect_kind == "image":
            base_cfg = InspectionConfig(task=args.task, backend=args.backend, preset=args.preset, scan_max_edge=args.scan_max_edge)
            tiling = base_cfg.tiling.model_copy(update={"tile_size": args.tile_size, "overlap": args.overlap})
            cfg = base_cfg.model_copy(update={"tiling": tiling})
            result = inspect_image(args.path, cfg, output_path=args.output)
            bundle = result.bundle
            if as_json:
                _print_json(bundle)
            else:
                summary = {
                    "bundle_id": bundle["bundle_id"],
                    "asset_id": bundle["asset"]["asset_id"],
                    "task": bundle["task"],
                    "quality_status": bundle["quality"]["status"],
                    "quality_warnings": bundle["quality"]["warnings"],
                    "detection_count": len(bundle["detections"]),
                    "candidate_regions": (bundle.get("anomalies") or {}).get("summary", {}).get("candidate_count", 0),
                    "geospatial_available": bundle["geospatial"].get("available"),
                    "output": result.output_path,
                    "total_ms": bundle["processing_timestamps"]["total_ms"],
                }
                print(json.dumps(summary, indent=2, sort_keys=True))
            return 0
        if args.command == "live":
            from skerry6.camera.live import run_live_camera

            cfg = InspectionConfig(task=args.task, backend=args.backend, preset=args.preset, scan_max_edge=args.scan_max_edge)
            tracker_config = TrackerConfig(
                iou_threshold=args.iou_threshold,
                min_hits=args.min_hits,
                max_misses=args.max_misses,
                index_backend=args.tracker_index,
            )
            payload = run_live_camera(
                args.source,
                args.output_dir,
                config=cfg,
                max_frames=args.max_frames,
                stride=args.stride,
                fps=args.fps,
                prediction_steps=args.prediction_steps,
                tracker_config=tracker_config,
            )
            if as_json:
                _print_json(payload)
            else:
                print(json.dumps({"frame_count": payload["frame_count"], "errors": len(payload["errors"]), "output_dir": args.output_dir}, indent=2, sort_keys=True))
            return 0
        if args.command == "inspect" and args.inspect_kind == "video":
            tracker_config = TrackerConfig(
                iou_threshold=args.iou_threshold,
                min_hits=args.min_hits,
                max_misses=args.max_misses,
                index_backend=args.tracker_index,
            )
            video_result = inspect_video(
                args.path,
                InspectionConfig(),
                output_dir=args.output_dir,
                stride=args.stride,
                max_frames=args.max_frames,
                tracking=args.tracking,
                tracker_config=tracker_config,
            )
            payload = {
                "source": video_result.source,
                "frame_count": video_result.frame_count,
                "frames": video_result.frames,
                "errors": video_result.errors,
                "tracking": video_result.tracking,
            }
            if as_json:
                _print_json(payload)
            else:
                tracking_summary = video_result.tracking or {}
                print(
                    json.dumps(
                        {
                            "source": video_result.source,
                            "frame_count": video_result.frame_count,
                            "errors": len(video_result.errors),
                            "tracking_enabled": bool(tracking_summary.get("enabled")),
                            "total_track_count": tracking_summary.get("total_track_count", 0),
                            "confirmed_track_count": tracking_summary.get("confirmed_track_count", 0),
                        },
                        indent=2,
                        sort_keys=True,
                    )
                )
            return 0
        if args.command == "quality" and args.quality_kind == "image":
            image, asset = load_image(args.path)
            report = assess_frame_quality(image)
            payload = {"asset": {"asset_id": asset["asset_id"], "sha256": asset["sha256"], "format": asset["format"], "width": asset["working_width"], "height": asset["working_height"]}, "quality": report}
            if as_json:
                _print_json(payload)
            else:
                print(json.dumps({"status": report["status"], "warnings": report["warnings"], "recommendations": {k: v["recommendation"] for k, v in report["task_assessment"].items()}}, indent=2, sort_keys=True))
            return 0
        if args.command == "calibrate" and args.calibrate_kind == "validate":
            return _calibration_validate(args.file, as_json)
        if args.command == "model" and args.model_kind == "list":
            return _model_list(as_json)
        if args.command == "model" and args.model_kind == "verify":
            return _model_verify(args.manifest, as_json)
        if args.command == "dataset" and args.dataset_kind == "validate":
            return _dataset_validate(args.manifest, as_json)
        if args.command == "evaluate" and args.evaluate_kind == "detection":
            return _evaluate_detection(args.config, as_json)
        if args.command == "evaluate" and args.evaluate_kind == "segmentation":
            return _evaluate_segmentation(args.config, as_json)
        if args.command == "train":
            return _train(args.config, as_json)
        if args.command == "benchmark" and args.benchmark_kind == "inference":
            return _benchmark_inference(args.config, as_json)
        if args.command == "evidence" and args.evidence_kind == "export":
            return _evidence_export(args.manifest, args.output, args.format, as_json)
        if args.command == "export" and args.export_kind == "evidence":
            return _evidence_export(args.manifest, args.output, "geojson", as_json)
        if args.command == "system" and args.system_kind == "info":
            payload = {"version": __version__, "milestone": PRODUCT_MILESTONE, "runtime": runtime_versions(), "backends": probe_backends(), "accelerators": probe_accelerators()}
            if as_json:
                _print_json(payload)
            else:
                print(json.dumps(payload, indent=2, sort_keys=True))
            return 0
        parser.print_help(sys.stderr)
        return 2
    except SkerryError as exc:
        if as_json:
            _print_json(exc.to_dict())
        else:
            sys.stderr.write(f"error [{exc.code}]: {exc.message}\n")
            if exc.stage:
                sys.stderr.write(f"  stage: {exc.stage}\n")
            for key, value in exc.details.items():
                sys.stderr.write(f"  {key}: {value}\n")
        return exc.exit_code
    except FileNotFoundError:
        if as_json:
            _print_json({"error": "FileNotFoundError", "code": "SKERRY_INPUT_INVALID", "message": "file not found"})
        else:
            sys.stderr.write("error [SKERRY_INPUT_INVALID]: file not found\n")
        return 2
    except json.JSONDecodeError:
        if as_json:
            _print_json({"error": "JSONDecodeError", "code": "SKERRY_INPUT_INVALID", "message": "invalid JSON input"})
        else:
            sys.stderr.write("error [SKERRY_INPUT_INVALID]: invalid JSON input\n")
        return 2
    except Exception as exc:
        if as_json:
            _print_json({"error": type(exc).__name__, "code": "SKERRY_INTERNAL_ERROR", "message": "internal error"})
        else:
            sys.stderr.write(f"error [SKERRY_INTERNAL_ERROR]: {type(exc).__name__}\n")
        return 70


if __name__ == "__main__":
    sys.exit(main())
