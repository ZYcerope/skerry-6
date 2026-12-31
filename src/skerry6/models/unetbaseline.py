from __future__ import annotations

import importlib.util
from typing import Any

import numpy as np

from skerry6.processing.color import ensure_rgb
from skerry6.utils.errors import ModelError
from skerry6.vision.segmentation import SegmentationMask

_LIBRARY: tuple[Any, Any, Any, Any, Any] | None = None
_ConvBlock: Any = None
CompactUNet: Any = None


def _torch_available() -> bool:
    return importlib.util.find_spec("torch") is not None


def _require_torch() -> Any:
    try:
        import torch
    except Exception as exc:  # pragma: no cover - torch optional
        raise ModelError("torch is required for this operation", stage="unet") from exc
    return torch


class _CachedTorch:
    torch: Any = None
    nn: Any = None
    F: Any = None


def _library() -> tuple[Any, Any, Any, Any, Any]:
    global _LIBRARY, _ConvBlock, CompactUNet
    if _LIBRARY is not None:
        return _LIBRARY
    torch = _require_torch()
    import torch.nn.functional as functional
    from torch import nn

    def num_groups(channels: int) -> int:
        groups = min(8, max(1, channels))
        while groups > 1 and channels % groups != 0:
            groups -= 1
        return groups

    class ConvBlock(nn.Module):
        def __init__(self, in_channels: int, out_channels: int) -> None:
            super().__init__()
            groups = num_groups(out_channels)
            self.block = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
                nn.GroupNorm(groups, out_channels),
                nn.ReLU(inplace=True),
                nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1),
                nn.GroupNorm(groups, out_channels),
                nn.ReLU(inplace=True),
            )

        def forward(self, x: Any) -> Any:
            return self.block(x)

    class CompactUNetImpl(nn.Module):
        def __init__(self, in_channels: int = 3, out_channels: int = 1, base_channels: int = 16) -> None:
            super().__init__()
            c1 = base_channels
            c2 = base_channels * 2
            c3 = base_channels * 4
            c4 = base_channels * 8
            self.in_channels = in_channels
            self.out_channels = out_channels
            self.enc1 = ConvBlock(in_channels, c1)
            self.enc2 = ConvBlock(c1, c2)
            self.enc3 = ConvBlock(c2, c3)
            self.enc4 = ConvBlock(c3, c4)
            self.pool = nn.MaxPool2d(2)
            self.up3 = nn.ConvTranspose2d(c4, c3, kernel_size=2, stride=2)
            self.dec3 = ConvBlock(c3 + c3, c3)
            self.up2 = nn.ConvTranspose2d(c3, c2, kernel_size=2, stride=2)
            self.dec2 = ConvBlock(c2 + c2, c2)
            self.up1 = nn.ConvTranspose2d(c2, c1, kernel_size=2, stride=2)
            self.dec1 = ConvBlock(c1 + c1, c1)
            self.head = nn.Conv2d(c1, out_channels, kernel_size=1)

        def forward(self, x: Any) -> Any:
            _, _, height, width = x.shape
            pad_h = (8 - height % 8) % 8
            pad_w = (8 - width % 8) % 8
            if pad_h or pad_w:
                x = functional.pad(x, (0, pad_w, 0, pad_h), mode="constant", value=0.0)
            e1 = self.enc1(x)
            e2 = self.enc2(self.pool(e1))
            e3 = self.enc3(self.pool(e2))
            e4 = self.enc4(self.pool(e3))
            d3 = self.dec3(torch.cat([self.up3(e4), e3], dim=1))
            d2 = self.dec2(torch.cat([self.up2(d3), e2], dim=1))
            d1 = self.dec1(torch.cat([self.up1(d2), e1], dim=1))
            out = self.head(d1)
            if pad_h or pad_w:
                out = out[:, :, :height, :width]
            return out

    ConvBlock.__name__ = "_ConvBlock"
    ConvBlock.__qualname__ = "_ConvBlock"
    CompactUNetImpl.__name__ = "CompactUNet"
    CompactUNetImpl.__qualname__ = "CompactUNet"
    globals()["_ConvBlock"] = ConvBlock
    globals()["CompactUNet"] = CompactUNetImpl
    _ConvBlock = ConvBlock
    CompactUNet = CompactUNetImpl
    _LIBRARY = (torch, nn, functional, ConvBlock, CompactUNetImpl)
    return _LIBRARY


def build_compact_unet(in_channels: int = 3, out_channels: int = 1, base_channels: int = 16) -> Any:
    _, _, _, _, model_cls = _library()
    return model_cls(in_channels=in_channels, out_channels=out_channels, base_channels=base_channels)


def dice_loss(logits: Any, targets: Any, epsilon: float = 1.0) -> Any:
    torch = _require_torch()
    if not torch.is_tensor(targets):  # type: ignore[no-untyped-call]
        targets = torch.as_tensor(targets)
    if targets.dim() == logits.dim() - 1:
        targets = targets.unsqueeze(1)
    logits_f = logits.float()
    targets = targets.to(dtype=torch.float32, device=logits_f.device).float()
    probabilities = torch.sigmoid(logits_f)
    numerator = 2 * (probabilities * targets).sum(dim=(1, 2, 3)) + epsilon
    denominator = probabilities.sum(dim=(1, 2, 3)) + targets.sum(dim=(1, 2, 3)) + epsilon
    return 1 - (numerator / denominator).mean()


class ClassicalSurfaceBaseline:
    backend_id = "reference_surface_baseline"
    label = "crack_candidate"
    class_id = 0

    def __init__(self, window: int = 7, sensitivity: float = 3.2, threshold: float = 0.5) -> None:
        if window < 3 or window % 2 == 0:
            raise ModelError("window must be an odd integer >= 3", stage="baseline")
        self.window = window
        self.sensitivity = float(sensitivity)
        self.threshold = float(threshold)

    @staticmethod
    def _box_mean(gray: np.ndarray, radius: int) -> np.ndarray:
        padded = np.pad(gray, radius, mode="reflect")
        cumulative = np.cumsum(np.cumsum(padded, axis=0), axis=1)
        cumulative = np.pad(cumulative, ((1, 0), (1, 0)), mode="constant")
        height, width = gray.shape
        size = 2 * radius + 1
        y0 = np.arange(height)
        x0 = np.arange(width)
        y1 = y0 + size
        x1 = x0 + size
        total = (
            cumulative[np.ix_(y1, x1)]
            - cumulative[np.ix_(y0, x1)]
            - cumulative[np.ix_(y1, x0)]
            + cumulative[np.ix_(y0, x0)]
        )
        result: np.ndarray = np.asarray(total / float(size * size), dtype=np.float32)
        return result

    def probability_map(self, image_rgb: np.ndarray) -> np.ndarray:
        rgb = ensure_rgb(image_rgb)
        if rgb.shape[0] < 3 or rgb.shape[1] < 3:
            return np.zeros(rgb.shape[:2], dtype=np.float32)
        from skerry6.runtime.cppbridge import cpp_surface_probability

        native: np.ndarray | None = cpp_surface_probability(rgb, self.window, self.sensitivity)
        if native is not None:
            return native
        rgb = rgb.astype(np.float32)
        gray = 0.299 * rgb[:, :, 0] + 0.587 * rgb[:, :, 1] + 0.114 * rgb[:, :, 2]
        radius = self.window // 2
        local_mean = self._box_mean(gray, radius)
        local_square_mean = self._box_mean(gray * gray, radius)
        local_variance = np.maximum(local_square_mean - local_mean * local_mean, 0.0)
        local_std = np.sqrt(local_variance)
        dark_ridge = np.clip(local_mean - gray, 0.0, None)
        response = dark_ridge / (local_std + 4.0)
        probability = 1.0 / (1.0 + np.exp(-self.sensitivity * (response - 1.0)))
        probability = np.where(dark_ridge > 6.0, probability, 0.0)
        result: np.ndarray = np.clip(probability, 0.0, 1.0).astype(np.float32)
        return result

    def predict(self, image_rgb: np.ndarray) -> SegmentationMask:
        return SegmentationMask(
            class_id=self.class_id,
            label=self.label,
            probability=self.probability_map(image_rgb),
            threshold=self.threshold,
        )


def model_summary(base_channels: int = 16) -> dict[str, Any]:
    if not _torch_available():
        return {"available": False, "reason": "torch_not_installed", "torch_required": True}
    model = build_compact_unet(base_channels=base_channels)
    parameters = sum(p.numel() for p in model.parameters())
    return {"available": True, "parameters": int(parameters), "base_channels": base_channels, "output_stride": 1}
