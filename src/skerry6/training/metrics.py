from __future__ import annotations

from typing import Any

_TORCH_AVAILABLE = False
try:
    import torch

    _TORCH_AVAILABLE = True
except Exception:  # pragma: no cover
    torch = None  # type: ignore[assignment]


def _require_torch() -> Any:
    if not _TORCH_AVAILABLE:
        raise RuntimeError("torch is required for training metrics")
    return torch


def _to_binary(tensor: Any, threshold: float = 0.5) -> Any:
    torch = _require_torch()
    if tensor.dtype.is_floating_point:
        return (torch.sigmoid(tensor) if tensor.dim() >= 4 and tensor.shape[1] == 1 else tensor) >= threshold
    return tensor.bool()


def _prepare(logits_or_probs: Any, targets: Any, threshold: float) -> tuple[Any, Any]:
    torch = _require_torch()
    logits_f = logits_or_probs.float()
    probs = torch.sigmoid(logits_f) if logits_f.dim() >= 4 and logits_f.shape[1] == 1 else logits_f
    preds = (probs >= threshold).float()
    tgt = targets.to(dtype=torch.float32, device=preds.device).float()
    if tgt.dim() == preds.dim() - 1:
        tgt = tgt.unsqueeze(1)
    return preds, tgt


def dice_coefficient(logits_or_probs: Any, targets: Any, threshold: float = 0.5, epsilon: float = 1e-6) -> float:
    torch = _require_torch()
    with torch.no_grad():
        preds, tgt = _prepare(logits_or_probs, targets, threshold)
        intersection = (preds * tgt).sum()
        union = preds.sum() + tgt.sum()
        return float((2 * intersection + epsilon) / (union + epsilon))


def iou_score(logits_or_probs: Any, targets: Any, threshold: float = 0.5, epsilon: float = 1e-6) -> float:
    torch = _require_torch()
    with torch.no_grad():
        preds, tgt = _prepare(logits_or_probs, targets, threshold)
        intersection = (preds * tgt).sum()
        union = preds.sum() + tgt.sum() - intersection
        return float((intersection + epsilon) / (union + epsilon))