from __future__ import annotations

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


def color_for_class(class_id: int, label: str) -> tuple[int, int, int]:
    key = label.strip().lower()
    if key in LABEL_TO_COLOR:
        return LABEL_TO_COLOR[key]
    return DEFAULT_CLASS_COLOR.get(int(class_id), PALETTE["other"])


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
