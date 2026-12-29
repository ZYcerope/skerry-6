from __future__ import annotations

from typing import Any

from skerry6.utils.errors import DatasetError


def validate_coco_detection(payload: dict[str, Any], *, width: int | None = None, height: int | None = None) -> dict[str, Any]:
    for key in ("images", "annotations", "categories"):
        if key not in payload:
            raise DatasetError("COCO payload misses required section", stage="annotations", details={"missing": key})
    images = {int(image["id"]): image for image in payload["images"]}
    if len(images) != len(payload["images"]):
        raise DatasetError("duplicate image ids in COCO payload", stage="annotations")
    categories = {int(cat["id"]): str(cat["name"]) for cat in payload["categories"]}
    if len(categories) != len(payload["categories"]):
        raise DatasetError("duplicate category ids in COCO payload", stage="annotations")
    invalid: list[dict[str, Any]] = []
    for ann in payload["annotations"]:
        ann_id = ann.get("id")
        image_id = int(ann.get("image_id", -1))
        if image_id not in images:
            invalid.append({"annotation_id": ann_id, "reason": "unknown_image_id"})
            continue
        if int(ann.get("category_id", -1)) not in categories:
            invalid.append({"annotation_id": ann_id, "reason": "unknown_category_id"})
            continue
        bbox = ann.get("bbox")
        if not isinstance(bbox, list) or len(bbox) != 4:
            invalid.append({"annotation_id": ann_id, "reason": "bbox_format"})
            continue
        x, y, w, h = (float(v) for v in bbox)
        if w <= 0 or h <= 0 or x < 0 or y < 0:
            invalid.append({"annotation_id": ann_id, "reason": "bbox_non_positive"})
            continue
        image = images[image_id]
        iw = width if width is not None else int(image.get("width", 0))
        ih = height if height is not None else int(image.get("height", 0))
        if iw > 0 and ih > 0 and (x + w > iw + 1e-6 or y + h > ih + 1e-6):
            invalid.append({"annotation_id": ann_id, "reason": "bbox_out_of_bounds"})
    return {
        "valid": not invalid,
        "image_count": len(images),
        "annotation_count": len(payload["annotations"]),
        "category_count": len(categories),
        "invalid": invalid,
    }
