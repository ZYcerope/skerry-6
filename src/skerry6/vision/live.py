from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

PALETTE: dict[str, tuple[int, int, int]] = {
    "human": (52, 111, 173),
    "vehicle": (191, 148, 48),
    "animal": (73, 143, 96),
    "aircraft": (103, 128, 178),
    "vegetation": (78, 136, 88),
    "wind": (137, 151, 164),
    "surface": (158, 103, 63),
    "other": (140, 140, 140),
}

DEFAULT_CLASS_COLOR: dict[int, tuple[int, int, int]] = {
    0: PALETTE["human"],
    1: PALETTE["vehicle"],
    2: PALETTE["animal"],
    3: PALETTE["aircraft"],
    4: PALETTE["vegetation"],
    5: PALETTE["wind"],
    6: PALETTE["surface"],
}

CLASS_COLOR_NAMES: dict[int, str] = {
    0: "blue",
    1: "yellow",
    2: "green",
    3: "blue_gray",
    4: "leaf_green",
    5: "slate",
    6: "brown",
}

LABEL_TO_COLOR: dict[str, tuple[int, int, int]] = {
    "human": PALETTE["human"],
    "person": PALETTE["human"],
    "pedestrian": PALETTE["human"],
    "vehicle": PALETTE["vehicle"],
    "car": PALETTE["vehicle"],
    "truck": PALETTE["vehicle"],
    "bus": PALETTE["vehicle"],
    "motorcycle": PALETTE["vehicle"],
    "animal": PALETTE["animal"],
    "hewan": PALETTE["animal"],
    "bird": PALETTE["animal"],
    "dog": PALETTE["animal"],
    "cat": PALETTE["animal"],
    "aircraft": PALETTE["aircraft"],
    "plane": PALETTE["aircraft"],
    "airplane": PALETTE["aircraft"],
    "drone": PALETTE["aircraft"],
    "vegetation": PALETTE["vegetation"],
    "leaf": PALETTE["vegetation"],
    "tree": PALETTE["vegetation"],
    "wind": PALETTE["wind"],
    "wind_affected": PALETTE["wind"],
    "surface": PALETTE["surface"],
    "crack_candidate": PALETTE["surface"],
    "surface_region_candidate": PALETTE["surface"],
    "other": PALETTE["other"],
}

MOTION_LABELS = {
    "static": "static",
    "moving": "moving",
    "wind": "wind_affected",
    "unknown": "unknown",
}


@dataclass(frozen=True)
class LiveSettings:
    steps: int = 5
    box_width: int = 2
    font_scale: float = 0.42
    threshold: float = 0.35
    min_area_pixels: int = 24
    max_regions: int = 64
    max_motion_markers: int = 16
    flow_scale: int = 160
    flow_grid: int = 12
    flow_magnitude: float = 0.9
    trail_length: int = 12
    label_width: int = 320
    wind_threshold: float = 0.35
    motion_threshold: float = 0.18
    static_threshold: float = 0.08
    min_track_hits: int = 2
    use_torch: bool = True
    use_onnx: bool = False
    device: str = "auto"

    def validate(self) -> None:
        if self.steps < 1 or self.steps > 8:
            raise ValueError("steps must be between 1 and 8")
        if self.box_width < 1 or self.box_width > 8:
            raise ValueError("box_width must be between 1 and 8")
        if self.font_scale <= 0.0 or self.font_scale > 4.0:
            raise ValueError("font_scale must be positive and at most 4")
        if not 0.0 <= self.threshold <= 1.0:
            raise ValueError("threshold must be in [0, 1]")
        if self.flow_grid < 2 or self.flow_grid > 64:
            raise ValueError("flow_grid must be between 2 and 64")


def color_for_class(class_id: int, label: str) -> tuple[int, int, int]:
    key = label.strip().lower()
    if key in LABEL_TO_COLOR:
        return LABEL_TO_COLOR[key]
    return DEFAULT_CLASS_COLOR.get(int(class_id), PALETTE["other"])


def color_name_for_class(class_id: int, label: str) -> str:
    key = label.strip().lower()
    if key in {"person", "pedestrian"}:
        return "blue"
    if key in {"car", "truck", "bus", "motorcycle"}:
        return "yellow"
    if key in {"hewan", "bird", "dog", "cat"}:
        return "green"
    if key in {"plane", "airplane", "drone"}:
        return "blue_gray"
    if key in {"leaf", "tree"}:
        return "leaf_green"
    if key in {"wind_affected"}:
        return "slate"
    if key in {"surface", "crack_candidate", "surface_region_candidate"}:
        return "brown"
    return CLASS_COLOR_NAMES.get(int(class_id), "gray")


def classify_motion(speed_px_per_s: float, *, wind_affected: bool = False, scale_px_per_s: float = 100.0) -> str:
    if wind_affected:
        return MOTION_LABELS["wind"]
    normalized = speed_px_per_s / max(scale_px_per_s, 1e-6)
    if normalized >= 0.35:
        return MOTION_LABELS["moving"]
    if normalized >= 0.08:
        return MOTION_LABELS["unknown"]
    return MOTION_LABELS["static"]


def build_detection_description(detection: dict[str, Any], track: dict[str, Any] | None) -> str:
    label = str(detection.get("label", "object")).replace("_", " ")
    confidence = float(detection.get("confidence", 0.0))
    parts = [f"{label} {confidence * 100:.0f}%"]
    if track is not None:
        speed = track.get("velocity_px_per_s") or [0.0, 0.0]
        speed_px = float((speed[0] ** 2 + speed[1] ** 2) ** 0.5)
        motion = str(track.get("motion") or "unknown")
        parts.extend([motion, f"{speed_px:.1f}px/s"])
        predictions = track.get("predicted_boxes") or []
        if predictions:
            last = predictions[-1]
            box = last.get("box_xyxy") or [0.0, 0.0, 0.0, 0.0]
            parts.append(f"next{len(predictions)}:{int(box[0])},{int(box[1])}")
    return " | ".join(parts)


def overlay_detections(image: np.ndarray, boxes: list[dict[str, Any]], *, box_width: int = 2, with_labels: bool = True) -> tuple[np.ndarray, list[dict[str, Any]]]:
    from PIL import Image, ImageDraw, ImageFont

    canvas = Image.fromarray(np.asarray(image, dtype=np.uint8), mode="RGB").convert("RGB")
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default()
    drawn: list[dict[str, Any]] = []
    for item in boxes:
        raw = item.get("box") or item.get("box_xyxy")
        if raw is None or len(raw) != 4:
            continue
        x0, y0, x1, y1 = (float(value) for value in raw)
        color = tuple(int(value) for value in item.get("color") or (140, 140, 140))
        draw.rectangle([x0, y0, x1, y1], outline=color, width=max(1, int(box_width)))
        description = str(item.get("description") or item.get("label") or "object")
        if with_labels:
            text_box = draw.textbbox((0, 0), description, font=font)
            text_w = max(1, text_box[2] - text_box[0])
            text_h = max(1, text_box[3] - text_box[1])
            tx = int(max(4, min(x0, canvas.width - text_w - 8)))
            ty = int(max(4, y0 - text_h - 8))
            draw.rectangle([tx - 2, ty - 2, tx + text_w + 2, ty + text_h + 2], fill=color)
            draw.text((tx, ty), description, fill=(255, 255, 255), font=font)
        for prediction in item.get("predicted_boxes") or []:
            predicted = prediction.get("box_xyxy") if isinstance(prediction, dict) else prediction
            if predicted is None or len(predicted) != 4:
                continue
            px0, py0, px1, py1 = (float(value) for value in predicted)
            draw.rectangle([px0, py0, px1, py1], outline=color, width=1)
            center_x = (px0 + px1) / 2.0
            center_y = (py0 + py1) / 2.0
            draw.ellipse([center_x - 3, center_y - 3, center_x + 3, center_y + 3], outline=color, width=1)
        drawn.append({"box_xyxy": [x0, y0, x1, y1], "color_rgb": list(color), "description": description})
    return np.asarray(canvas, dtype=np.uint8), drawn


def render_live_panel(image: np.ndarray, payload: dict[str, Any], *, label_width: int = 320) -> np.ndarray:
    from PIL import Image, ImageDraw, ImageFont

    frame = Image.fromarray(np.asarray(image, dtype=np.uint8), mode="RGB").convert("RGB")
    font = ImageFont.load_default()
    panel = Image.new("RGB", (max(120, int(label_width)), frame.height), (28, 32, 38))
    draw = ImageDraw.Draw(panel)
    lines = [f"Skerry-6 {payload.get('software_version', '')} live"]
    lines.append(f"fps={float(payload.get('fps', 0.0)):.1f} latency={float(payload.get('latency_ms', 0.0)):.1f}ms")
    lines.append(f"mode={payload.get('mode', 'classical')} objects={len(payload.get('boxes') or [])}")
    lines.append(f"flow_wind={bool(payload.get('wind_detected', False))}")
    for detection in payload.get("boxes") or []:
        lines.append(f"- {detection.get('description', '')[:44]}")
    y = 8
    for line in lines:
        draw.text((8, y), line[:48], fill=(225, 230, 235), font=font)
        y += 14
        if y > panel.height - 16:
            break
    combined = Image.new("RGB", (frame.width + panel.width, frame.height), (28, 32, 38))
    combined.paste(frame, (0, 0))
    combined.paste(panel, (frame.width, 0))
    return np.asarray(combined, dtype=np.uint8)
