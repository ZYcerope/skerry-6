from __future__ import annotations

import importlib
from typing import Any

import numpy as np

from skerry6.processing.color import ensure_rgb, normalize_rgb
from skerry6.processing.transforms import LetterboxTransform, letterbox_image
from skerry6.utils.errors import ModelError
from skerry6.vision.detection import Detection

APACHE_VARIANTS = ("nano", "small", "medium", "large")
SEG_APACHE_VARIANTS = ("seg-nano", "seg-small", "seg-medium", "seg-large")
PLATFORM_LICENSE_VARIANTS = ("atto", "femto", "pico", "xl", "2xl", "nano-nas", "small-nas", "medium-nas", "large-nas")
DEFAULT_CLASSES = [
    "person",
    "bicycle",
    "car",
    "motorcycle",
    "airplane",
    "bus",
    "train",
    "truck",
    "boat",
    "traffic light",
    "fire hydrant",
    "stop sign",
    "parking meter",
    "bench",
    "bird",
    "cat",
    "dog",
    "horse",
    "sheep",
    "cow",
    "elephant",
    "bear",
    "zebra",
    "giraffe",
    "backpack",
    "umbrella",
    "handbag",
    "tie",
    "suitcase",
    "frisbee",
    "skis",
    "snowboard",
    "sports ball",
    "kite",
    "baseball bat",
    "baseball glove",
    "skateboard",
    "surfboard",
    "tennis racket",
    "bottle",
    "wine glass",
    "cup",
    "fork",
    "knife",
    "spoon",
    "bowl",
    "banana",
    "apple",
    "sandwich",
    "orange",
    "broccoli",
    "carrot",
    "hot dog",
    "pizza",
    "donut",
    "cake",
    "chair",
    "couch",
    "potted plant",
    "bed",
    "dining table",
    "toilet",
    "tv",
    "laptop",
    "mouse",
    "remote",
    "keyboard",
    "cell phone",
    "microwave",
    "oven",
    "toaster",
    "sink",
    "refrigerator",
    "book",
    "clock",
    "vase",
    "scissors",
    "teddy bear",
    "hair drier",
    "toothbrush",
]


def variant_license(variant: str) -> dict[str, str]:
    key = variant.lower()
    if key in APACHE_VARIANTS:
        return {"variant": key, "code_license": "Apache-2.0", "weight_license": "Apache-2.0", "commercial_status": "approved"}
    if key in SEG_APACHE_VARIANTS:
        return {"variant": key, "code_license": "Apache-2.0", "weight_license": "Apache-2.0", "commercial_status": "approved"}
    if key in PLATFORM_LICENSE_VARIANTS:
        return {
            "variant": key,
            "code_license": "Apache-2.0",
            "weight_license": "Roboflow-Platform-Model-License",
            "commercial_status": "conditional",
        }
    return {"variant": key, "code_license": "unknown", "weight_license": "unknown", "commercial_status": "unknown"}


def package_available() -> bool:
    try:
        importlib.import_module("rfdetr")
    except Exception:
        return False
    return True


class RFDetrAdapter:
    backend_id = "rfdetr"

    def __init__(self, variant: str = "small", weights: str | None = None, threshold: float = 0.25, device: str = "cpu") -> None:
        info = variant_license(variant)
        if info["commercial_status"] != "approved":
            raise ModelError("selected RF-DETR variant is not approved for default commercial use", stage="rfdetr", details=info)
        if not package_available():
            raise ModelError("rfdetr package is not installed; install the detection extra", stage="rfdetr")
        module = importlib.import_module("rfdetr")
        model_cls = getattr(module, "RFDETRBase", None)
        if model_cls is None:
            raise ModelError("rfdetr package does not expose RFDETRBase", stage="rfdetr")
        self.variant = variant.lower()
        self.threshold = float(threshold)
        self.device = device
        self.model = model_cls(pretrain_weights=weights) if weights else model_cls()
        self.input_size = 640
        self.label_map = {index: name for index, name in enumerate(DEFAULT_CLASSES)}

    def preprocess(self, image_rgb: np.ndarray) -> tuple[np.ndarray, LetterboxTransform]:
        rgb = ensure_rgb(image_rgb)
        letterboxed, transform = letterbox_image(rgb, self.input_size, self.input_size)
        normalized = normalize_rgb(letterboxed, (0.485, 0.456, 0.406), (0.229, 0.224, 0.225))
        chw = np.transpose(normalized, (2, 0, 1)).astype(np.float32)
        return chw, transform

    def predict(self, image_rgb: np.ndarray) -> list[Detection]:
        chw, transform = self.preprocess(image_rgb)
        import torch

        tensor = torch.from_numpy(chw).unsqueeze(0)
        if self.device != "cpu":
            tensor = tensor.to(self.device)
        with torch.inference_mode():
            output = self.model(tensor)
        raw = output if isinstance(output, (list, tuple)) else [output]
        detections: list[Detection] = []
        for item in raw:
            if not hasattr(item, "xyxy"):
                continue
            boxes = item.xyxy
            if hasattr(boxes, "detach"):
                boxes = boxes.detach().cpu().numpy()
            scores = item.confidence
            if hasattr(scores, "detach"):
                scores = scores.detach().cpu().numpy()
            classes = item.class_id
            if hasattr(classes, "detach"):
                classes = classes.detach().cpu().numpy()
            for box, score, class_id in zip(boxes, scores, classes, strict=True):
                if float(score) < self.threshold:
                    continue
                restored = transform.to_source((float(box[0]), float(box[1]), float(box[2]), float(box[3])))
                label = self.label_map.get(int(class_id), f"class_{int(class_id)}")
                detections.append(
                    Detection(
                        class_id=int(class_id),
                        label=label,
                        confidence=float(min(max(score, 0.0), 1.0)),
                        box=restored,
                        extra={"model": f"rfdetr-{self.variant}", "calibrated_probability": False},
                    )
                )
        return detections
