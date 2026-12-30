from __future__ import annotations

import os
import tempfile
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

from skerry6.config.defaults import NON_CLAIMS
from skerry6.config.settings import InspectionConfig
from skerry6.evidence.export import export_bundle
from skerry6.evidence.hashing import canonical_digest, sha256_file
from skerry6.evidence.manifests import build_bundle_id, validate_bundle
from skerry6.geospatial.association import GeospatialContext, associate_pixel_points
from skerry6.io.imageinput import load_image
from skerry6.io.videoinput import decode_frames, video_source_record
from skerry6.models.provenance import build_model_provenance
from skerry6.models.unetbaseline import ClassicalSurfaceBaseline
from skerry6.pipeline.results import InspectionResult, VideoInspectionResult
from skerry6.pipeline.stages import StageClock
from skerry6.processing.quality import assess_image_quality
from skerry6.processing.tiling import Tile, plan_tiles
from skerry6.runtime.backends import probe_backends
from skerry6.tracking.tracker import MultiObjectTracker, TrackerConfig
from skerry6.utils.errors import PipelineError, SkerryError
from skerry6.utils.logging import StructuredLogger
from skerry6.utils.versions import runtime_versions
from skerry6.version import __version__
from skerry6.vision.anomalies import anomaly_summary, extract_anomaly_regions, regions_from_stats
from skerry6.vision.detection import Detection
from skerry6.vision.measurements import mask_measurements
from skerry6.vision.postprocess import (
    detections_payload,
    filter_detections,
    non_max_suppression,
    normalize_box,
)
from skerry6.vision.segmentation import (
    SegmentationMask,
    component_stats,
    connected_components,
    merge_tile_probabilities,
)

PRODUCT_MILESTONE = "01.0 BETA"


def _now() -> str:
    return datetime.now(UTC).isoformat()


def _tile_probabilities(image: np.ndarray, baseline: ClassicalSurfaceBaseline, config: InspectionConfig) -> tuple[np.ndarray, list[dict[str, Any]]]:
    height, width = image.shape[0], image.shape[1]
    tile_size = config.tiling.tile_size
    overlap = config.tiling.overlap
    if height * width > 16_000_000:
        tile_size = max(tile_size, 1280)
        overlap = 0
    tiles: list[Tile] = plan_tiles(width, height, tile_size, overlap, config.tiling.max_tiles)
    tile_maps: list[dict[str, Any]] = []
    workers = min(4, os.cpu_count() or 1) if len(tiles) > 4 else 1
    if workers > 1:
        from concurrent.futures import ThreadPoolExecutor

        def evaluate(tile: Tile) -> dict[str, Any]:
            crop = image[tile.y : tile.y_max, tile.x : tile.x_max]
            probability = baseline.probability_map(crop)
            return {
                "index": tile.index,
                "x": tile.x,
                "y": tile.y,
                "width": tile.width,
                "height": tile.height,
                "overlap": config.tiling.overlap,
                "probability": probability,
            }

        with ThreadPoolExecutor(max_workers=workers) as pool:
            tile_maps = list(pool.map(evaluate, tiles))
    else:
        for tile in tiles:
            crop = image[tile.y : tile.y_max, tile.x : tile.x_max]
            probability = baseline.probability_map(crop)
            tile_maps.append(
                {
                    "index": tile.index,
                    "x": tile.x,
                    "y": tile.y,
                    "width": tile.width,
                    "height": tile.height,
                    "overlap": config.tiling.overlap,
                    "probability": probability,
                }
            )
    merged = merge_tile_probabilities(tile_maps, (height, width), blend_overlap=True)
    provenance = [
        {"index": t["index"], "x": t["x"], "y": t["y"], "width": t["width"], "height": t["height"], "overlap": t["overlap"]}
        for t in tile_maps
    ]
    return merged, provenance


def _reference_detections(probability: np.ndarray, threshold: float) -> list[Detection]:
    binary = probability >= threshold
    height, width = probability.shape
    native = component_stats(binary, probability)
    if native is not None:
        stats, scores = native
        native_detections: list[Detection] = []
        for index, (_, x0, y0, x1, y1, area) in enumerate(stats):
            if area < 12:
                continue
            box = (float(x0), float(y0), float(x1), float(y1))
            confidence = scores[index] if index < len(scores) else 0.0
            native_detections.append(
                Detection(
                    class_id=0,
                    label="surface_region_candidate",
                    confidence=min(max(confidence, 0.0), 1.0),
                    box=box,
                    clipped=False,
                    normalized_box=normalize_box(box, width, height),
                    extra={"backend": "reference_surface_baseline", "calibrated_probability": False},
                )
            )
        return non_max_suppression(native_detections, 0.5, class_aware=True)
    labels, count = connected_components(binary)
    detections: list[Detection] = []
    for component in range(1, count + 1):
        component_mask = labels == component
        area = int(np.count_nonzero(component_mask))
        if area < 12:
            continue
        ys, xs = np.nonzero(component_mask)
        box = (float(xs.min()), float(ys.min()), float(xs.max()) + 1, float(ys.max()) + 1)
        confidence = float(np.mean(probability[component_mask]))
        detections.append(
            Detection(
                class_id=0,
                label="surface_region_candidate",
                confidence=min(max(confidence, 0.0), 1.0),
                box=box,
                clipped=False,
                normalized_box=normalize_box(box, width, height),
                extra={"backend": "reference_surface_baseline", "calibrated_probability": False},
            )
        )
    return non_max_suppression(detections, 0.5, class_aware=True)


def _geospatial_payload(points_xy: np.ndarray | None, context: GeospatialContext | None, asset: dict[str, Any]) -> dict[str, Any]:
    if context is None:
        result = associate_pixel_points(
            np.zeros((0, 2)), GeospatialContext(None, None, None, None, None, None)
        )
        result["asset_gps"] = asset.get("gps") or {}
        result["note"] = "no geospatial context supplied; image-space evidence only"
        return result
    if points_xy is None or len(points_xy) == 0:
        points_xy = np.array([[asset["working_width"] / 2.0, asset["working_height"] / 2.0]], dtype=np.float64)
    result = associate_pixel_points(points_xy, context)
    result["asset_gps"] = asset.get("gps") or {}
    if result.get("available") and isinstance(result.get("coordinates"), list) and result["coordinates"]:
        result["footprint"] = None
    return result


def inspect_image(
    path: str | Path,
    config: InspectionConfig | None = None,
    *,
    output_path: str | Path | None = None,
    geospatial_context: GeospatialContext | None = None,
    logger: StructuredLogger | None = None,
) -> InspectionResult:
    cfg = config or InspectionConfig()
    log = logger or StructuredLogger(level="warning")
    clock = StageClock()
    started_at = _now()
    source = Path(path)
    try:
        preview_max_edge = cfg.scan_max_edge if cfg.preset == "fast" else None
        with clock.measure("decode_and_validate"):
            image, asset = load_image(source, cfg.resources, apply_orientation_flag=cfg.apply_orientation, preview_max_edge=preview_max_edge)
        asset_id = asset["asset_id"]
        with log.stage("inspect_image", asset_id=asset_id):
            quality_image = image
            quality_proxy_scale = 1
            pixels = image.shape[0] * image.shape[1]
            if pixels > 32_000_000:
                quality_proxy_scale = 4
            elif pixels > 16_000_000:
                quality_proxy_scale = 2
            if quality_proxy_scale != 1:
                quality_image = image[::quality_proxy_scale, ::quality_proxy_scale]
            with clock.measure("quality"):
                quality = assess_image_quality(quality_image, cfg.quality, task=cfg.task)
            if quality_proxy_scale != 1:
                quality["quality_proxy_scale"] = quality_proxy_scale
            segmentation_payload: dict[str, Any] | None = None
            anomalies_payload: dict[str, Any] | None = None
            measurements_payload: dict[str, Any] | None = None
            detections: list[Detection] = []
            model_payload: dict[str, Any]
            preprocessing_payload: dict[str, Any]
            pixel_points: np.ndarray | None = None
            if cfg.task == "quality_only":
                model_payload = {"backend": "none", "identifier": "quality_only", "weight_digest": None, "calibrated_probability": False}
                preprocessing_payload = {"transform_id": "none", "operations": [{"op": "orientation", "applied": asset["orientation_applied"]}]}
            elif cfg.task == "object_detection":
                if cfg.backend == "rfdetr":
                    from skerry6.models.rfdetradapter import RFDetrAdapter

                    adapter = RFDetrAdapter(variant="small")
                    with clock.measure("inference"):
                        raw_detections = adapter.predict(image)
                    detections = filter_detections(raw_detections, cfg.tiling.confidence_threshold)
                    model_payload = {
                        "backend": "rfdetr",
                        "identifier": f"rfdetr-{adapter.variant}",
                        "weight_digest": None,
                        "calibrated_probability": False,
                        "status": "experimental",
                    }
                    preprocessing_payload = {
                        "transform_id": "rfdetr_letterbox_v1",
                        "operations": [
                            {"op": "letterbox", "target": [adapter.input_size, adapter.input_size]},
                            {"op": "normalize", "mean": [0.485, 0.456, 0.406], "std": [0.229, 0.225, 0.225]},
                        ],
                    }
                else:
                    baseline = ClassicalSurfaceBaseline(threshold=cfg.tiling.confidence_threshold)
                    with clock.measure("preprocessing"):
                        probability, tile_provenance = _tile_probabilities(image, baseline, cfg)
                    with clock.measure("inference"):
                        detections = _reference_detections(probability, cfg.tiling.confidence_threshold)
                    detections = filter_detections(detections, cfg.tiling.confidence_threshold)
                    model_payload = {
                        "backend": "reference_surface_baseline",
                        "identifier": "reference_surface_baseline@1",
                        "weight_digest": None,
                        "calibrated_probability": False,
                        "status": "reference_backend_not_a_trained_model",
                    }
                    preprocessing_payload = {
                        "transform_id": "tile_baseline_v1",
                        "operations": [
                            {"op": "orientation", "applied": asset["orientation_applied"]},
                            {"op": "tile_plan", "tile_size": cfg.tiling.tile_size, "overlap": cfg.tiling.overlap, "tiles": tile_provenance},
                        ],
                    }
                if detections:
                    centers = np.array([[(d.box[0] + d.box[2]) / 2.0, (d.box[1] + d.box[3]) / 2.0] for d in detections], dtype=np.float64)
                    pixel_points = centers
                measurements_payload = {
                    "available": True,
                    "measurement_basis": "image_space_pixels",
                    "detection_count": len(detections),
                    "metric_measurement": None,
                }
            else:
                baseline = ClassicalSurfaceBaseline(threshold=0.5)
                with clock.measure("preprocessing"):
                    probability, tile_provenance = _tile_probabilities(image, baseline, cfg)
                with clock.measure("inference"):
                    mask = SegmentationMask(class_id=0, label="crack_candidate", probability=probability, threshold=0.5)
                    binary = mask.binary()
                with clock.measure("postprocessing"):
                    native_stats = component_stats(binary, probability)
                    stats = native_stats[0] if native_stats is not None else None
                    if native_stats is not None:
                        regions = regions_from_stats(mask.label, native_stats[0], native_stats[1], 12, 128)
                    else:
                        regions = extract_anomaly_regions(mask, min_area_pixels=12, max_regions=128)
                    anomalies_payload = {"regions": regions, "summary": anomaly_summary(regions)}
                    segmentation_payload = mask.to_record()
                    segmentation_payload["tiles"] = tile_provenance
                    segmentation_payload["source_coordinate_restoration"] = "full_frame_blended_overlap"
                    measurements_payload = mask_measurements(binary, stats=stats)
                    if regions:
                        pixel_points = np.array(
                            [[(r["bbox_xyxy"][0] + r["bbox_xyxy"][2]) / 2.0, (r["bbox_xyxy"][1] + r["bbox_xyxy"][3]) / 2.0] for r in regions],
                            dtype=np.float64,
                        )
                model_payload = {
                    "backend": "reference_surface_baseline",
                    "identifier": "reference_surface_baseline@1",
                    "weight_digest": None,
                    "calibrated_probability": False,
                    "status": "reference_backend_not_a_trained_model",
                }
                preprocessing_payload = {
                    "transform_id": "tile_baseline_v1",
                    "operations": [
                        {"op": "orientation", "applied": asset["orientation_applied"]},
                        {"op": "tile_plan", "tile_size": cfg.tiling.tile_size, "overlap": cfg.tiling.overlap, "tiles": tile_provenance},
                    ],
                }
            preprocessing_payload["preset"] = cfg.preset
            if cfg.preset != "balanced":
                preprocessing_payload["operations"] = [
                    *preprocessing_payload.get("operations", []),
                    {
                        "op": "scan_preset",
                        "preset": cfg.preset,
                        "preview_applied": bool(asset.get("preview_applied")),
                        "preview_max_edge": asset.get("preview_max_edge"),
                    },
                ]
            with clock.measure("geospatial"):
                geospatial_payload = _geospatial_payload(pixel_points, geospatial_context, asset)
            warnings: list[str] = []
            warnings.extend(f"quality:{code}" for code in quality["warnings"])
            warnings.extend(f"metadata:{code}" for code in asset.get("metadata_warnings", []))
            if not geospatial_payload.get("available"):
                warnings.extend(f"geospatial:{code}" for code in geospatial_payload.get("reason_codes", []))
            config_digest = canonical_digest(cfg.model_dump())
            model_digest = str(model_payload.get("weight_digest") or model_payload["identifier"])
            model_provenance = build_model_provenance(
                architecture=str(model_payload.get("backend", "none")),
                model_version=str(model_payload.get("identifier", "none")),
                code_license="PolyForm-Noncommercial-1.0.0",
                weight_license="no_weights_reference_baseline" if model_payload.get("backend") == "reference_surface_baseline" else "not_applicable_no_weights_bundled",
                preprocessor_version=str(preprocessing_payload.get("transform_id", "none")),
                commercial_review_status="approved_reference_only",
                experimental=model_payload.get("backend") == "rfdetr",
            )
            bundle: dict[str, Any] = {
                "schema_version": "1.0.0",
                "bundle_id": build_bundle_id(asset["sha256"], model_digest, config_digest),
                "software_version": __version__,
                "product_milestone": PRODUCT_MILESTONE,
                "task": cfg.task,
                "asset": dict(asset),
                "quality": quality,
                "preprocessing": preprocessing_payload,
                "model": model_payload,
                "model_provenance": model_provenance,
                "detections": detections_payload(detections),
                "segmentation": segmentation_payload,
                "anomalies": anomalies_payload,
                "measurements": measurements_payload,
                "geospatial": geospatial_payload,
                "human_review_status": "pending_review",
                "warnings": sorted(set(warnings)),
                "non_claims": list(NON_CLAIMS),
                "config_digest": config_digest,
                "runtime": {"versions": runtime_versions(), "backends": probe_backends()},
                "processing_timestamps": {"started_at": started_at, "finished_at": _now()},
                "output_hashes": {},
            }
            bundle["processing_timestamps"]["stage_timings_ms"] = dict(clock.timings_ms)
            bundle["processing_timestamps"]["total_ms"] = clock.total_ms()
            validate_bundle(bundle)
            bundle["output_hashes"] = {"bundle_content": canonical_digest({k: v for k, v in bundle.items() if k != "output_hashes"})}
            if output_path is not None:
                export_bundle(bundle, output_path)
            return InspectionResult(bundle=bundle, output_path=str(output_path) if output_path is not None else None)
    except SkerryError:
        raise
    except Exception as exc:
        raise PipelineError("image inspection failed", stage="runner", details={"name": source.name, "reason": type(exc).__name__}) from exc


def _tracking_detections(bundle: dict[str, Any]) -> list[Detection]:
    detections: list[Detection] = []
    for item in bundle.get("detections") or []:
        box = tuple(float(v) for v in item["box"])
        detections.append(
            Detection(
                class_id=int(item["class_id"]),
                label=str(item["label"]),
                confidence=float(item["confidence"]),
                box=(box[0], box[1], box[2], box[3]),
                clipped=bool(item.get("clipped", False)),
            )
        )
    if detections:
        return detections
    anomalies = bundle.get("anomalies") or {}
    for region in anomalies.get("regions") or []:
        box = tuple(float(v) for v in region["bbox_xyxy"])
        detections.append(
            Detection(
                class_id=0,
                label=str(region.get("label", "surface_region_candidate")),
                confidence=float(region.get("anomaly_score", 0.0)),
                box=(box[0], box[1], box[2], box[3]),
            )
        )
    return detections


def inspect_video(
    path: str | Path,
    config: InspectionConfig | None = None,
    *,
    output_dir: str | Path | None = None,
    stride: int | None = None,
    max_frames: int | None = None,
    tracking: bool = True,
    tracker_config: TrackerConfig | None = None,
    logger: StructuredLogger | None = None,
) -> VideoInspectionResult:
    from skerry6.config.settings import VideoLimits

    cfg = config or InspectionConfig()
    limits = VideoLimits(stride=stride or 1, max_frames=max_frames or 50)
    source = Path(path)
    record = video_source_record(source)
    frames: list[dict[str, Any]] = []
    errors: list[dict[str, Any]] = []
    base_dir = Path(output_dir) if output_dir is not None else None
    if base_dir is not None:
        base_dir.mkdir(parents=True, exist_ok=True)
    tracker = MultiObjectTracker(tracker_config) if tracking else None
    temp_dir = tempfile.TemporaryDirectory() if base_dir is None else None
    work_dir = base_dir if base_dir is not None else Path(temp_dir.name) if temp_dir is not None else Path(".")
    try:
        for frame in decode_frames(source, limits, stride=stride, max_frames=max_frames):
            frame_meta: dict[str, Any] = {
                "frame_index": frame.frame_index,
                "presentation_time_s": frame.presentation_time_s,
                "synchronization": record["synchronization"],
                "dimensions": [int(frame.image_rgb.shape[1]), int(frame.image_rgb.shape[0])],
            }
            frame_path = work_dir / f"frame_{frame.frame_index:06d}.png"
            _save_frame(frame.image_rgb, frame_path)
            try:
                output_path = base_dir / f"frame_{frame.frame_index:06d}.evidence.json" if base_dir is not None else None
                result = inspect_image(frame_path, cfg, output_path=output_path, logger=logger)
                frame_meta["bundle_id"] = result.bundle["bundle_id"]
                if result.output_path is not None:
                    frame_meta["evidence_path"] = result.output_path
                if tracker is not None:
                    timestamp_ns = int(round(float(frame.presentation_time_s) * 1e9))
                    active_tracks = tracker.update(_tracking_detections(result.bundle), timestamp_ns)
                    frame_meta["tracks"] = [track.to_dict() for track in active_tracks]
                    frame_meta["track_ids"] = [track.track_id for track in active_tracks]
            except SkerryError as exc:
                frame_meta["error"] = exc.to_dict()
                errors.append(frame_meta["error"])
            finally:
                frame_path.unlink(missing_ok=True)
            frames.append(frame_meta)
    finally:
        if temp_dir is not None:
            temp_dir.cleanup()
    tracking_payload: dict[str, Any] = {"enabled": False, "tracks": [], "total_track_count": 0}
    if tracker is not None:
        all_tracks = [track.to_dict() for track in tracker.tracks()]
        active_tracks = [track for track in tracker.tracks() if track.status != "terminated"]
        tracking_payload = {
            "enabled": True,
            "schema": "tracking_summary_v1",
            "scope": "sequence_local_ids_not_global_identity",
            "index": tracker.describe(),
            "config": {
                "iou_threshold": tracker.config.iou_threshold,
                "min_hits": tracker.config.min_hits,
                "max_misses": tracker.config.max_misses,
                "class_aware": tracker.config.class_aware,
                "max_extrapolation_s": tracker.config.max_extrapolation_s,
            },
            "frame_count": len(frames),
            "total_track_count": len(all_tracks),
            "active_track_count": len(active_tracks),
            "confirmed_track_count": sum(1 for track in all_tracks if track["status"] == "confirmed"),
            "lost_track_count": sum(1 for track in all_tracks if track["status"] == "lost"),
            "terminated_track_count": sum(1 for track in all_tracks if track["status"] == "terminated"),
            "tracks": all_tracks,
        }
    return VideoInspectionResult(source=record, frames=frames, frame_count=len(frames), errors=errors, tracking=tracking_payload)


def _save_frame(image: np.ndarray, path: Path) -> None:
    from PIL import Image

    Image.fromarray(image, mode="RGB").save(path, format="PNG")


def footprint_for_context(context: GeospatialContext) -> list[list[float]] | None:
    if context.calibration is None or context.camera_to_world is None or context.plane is None:
        return None
    from skerry6.camera.geometry import plane_footprint

    try:
        return plane_footprint(context.calibration, context.camera_to_world, context.plane)
    except SkerryError:
        return None


def verify_source_digest(path: str | Path, expected: str) -> bool:
    return sha256_file(path) == expected
