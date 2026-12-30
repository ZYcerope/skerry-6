from __future__ import annotations

from typing import Any

import torch


def _to_binary(tensor: Any, threshold: float = 0.5) -> Any:
    if tensor.dtype.is_floating_point:
        return (torch.sigmoid(tensor) if tensor.dim() >= 4 and tensor.shape[1] == 1 else tensor) >= threshold
    return tensor.bool()


def dice_coefficient(logits_or_probs: Any, targets: Any, threshold: float = 0.5, epsilon: float = 1e-6) -> float:
    with torch.no_grad():
        if logits_or_probs.dim() >= 4 and logits_or_probs.shape[1] == 1:
            probs = torch.sigmoid(logits_or_probs)
        else:
            probs = logits_or_probs
        preds = (probs >= threshold).float()
        tgt = targets.float()
        if tgt.dim() == preds.dim() - 1:
            tgt = tgt.unsqueeze(1)
        intersection = (preds * tgt).sum()
        union = preds.sum() + tgt.sum()
        return float((2 * intersection + epsilon) / (union + epsilon))


def iou_score(logits_or_probs: Any, targets: Any, threshold: float = 0.5, epsilon: float = 1e-6) -> float:
    with torch.no_grad():
        if logits_or_probs.dim() >= 4 and logits_or_probs.shape[1] == 1:
            probs = torch.sigmoid(logits_or_probs)
        else:
            probs = logits_or_probs
        preds = (probs >= threshold).float()
        tgt = targets.float()
        if tgt.dim() == preds.dim() - 1:
            tgt = tgt.unsqueeze(1)
        intersection = (preds * tgt).sum()
        union = preds.sum() + tgt.sum() - intersection
        return float((intersection + epsilon) / (union + epsilon))