from __future__ import annotations

from pathlib import Path
from typing import Any

_TORCH_AVAILABLE = False
try:
    import torch
    from torch.utils.data import Dataset as _TorchDataset

    _TORCH_AVAILABLE = True
except Exception:  # pragma: no cover
    torch = None  # type: ignore[assignment]
    _TorchDataset = object  # type: ignore[assignment,misc]


def _is_path(value: Any) -> bool:
    return isinstance(value, (str, Path))


def _load_image(value: Any, size: int | None) -> Any:
    if not _TORCH_AVAILABLE:
        raise RuntimeError("torch is required for ImageMaskDataset")
    if torch.is_tensor(value):  # type: ignore[no-untyped-call]
        tensor = value.float()
        if tensor.dim() == 3 and tensor.shape[0] not in (1, 3):
            tensor = tensor.permute(2, 0, 1).contiguous().float()
        if size is not None and (tensor.shape[-2] != size or tensor.shape[-1] != size):
            tensor = torch.nn.functional.interpolate(
                tensor.unsqueeze(0), size=(size, size), mode="bilinear", align_corners=False
            ).squeeze(0)
        if tensor.max() > 1.0:
            tensor = tensor / 255.0
        return tensor
    # numpy array
    try:
        import numpy as np

        if isinstance(value, np.ndarray):
            tensor = torch.from_numpy(value).float()
            if tensor.dim() == 3 and tensor.shape[-1] in (1, 3):
                tensor = tensor.permute(2, 0, 1).contiguous()
            if size is not None and (tensor.shape[-2] != size or tensor.shape[-1] != size):
                tensor = torch.nn.functional.interpolate(
                    tensor.unsqueeze(0), size=(size, size), mode="bilinear", align_corners=False
                ).squeeze(0)
            if tensor.max() > 1.0:
                tensor = tensor / 255.0
            return tensor
    except Exception:
        pass
    # PIL or path
    from PIL import Image

    if _is_path(value):
        img = Image.open(value).convert("RGB")
    else:
        img = value.convert("RGB") if hasattr(value, "convert") else Image.fromarray(value)
    if size is not None:
        img = img.resize((size, size))
    tensor = torch.from_numpy(__import__("numpy").array(img)).float().permute(2, 0, 1) / 255.0
    return tensor


def _load_mask(value: Any, size: int | None) -> Any:
    if not _TORCH_AVAILABLE:
        raise RuntimeError("torch is required for ImageMaskDataset")
    if torch.is_tensor(value):  # type: ignore[no-untyped-call]
        tensor = value.float()
        if tensor.dim() == 3:
            tensor = tensor[0] if tensor.shape[0] == 1 else tensor.mean(dim=0)
        if size is not None and (tensor.shape[-2] != size or tensor.shape[-1] != size):
            tensor = torch.nn.functional.interpolate(
                tensor.unsqueeze(0).unsqueeze(0), size=(size, size), mode="nearest"
            ).squeeze(0).squeeze(0)
        return (tensor > 0.5).float().unsqueeze(0)
    try:
        import numpy as np

        if isinstance(value, np.ndarray):
            tensor = torch.from_numpy(value).float()
            if tensor.dim() == 3:
                tensor = tensor[:, :, 0] if tensor.shape[-1] >= 1 else tensor.mean(dim=-1)
            if size is not None and (tensor.shape[-2] != size or tensor.shape[-1] != size):
                tensor = torch.nn.functional.interpolate(
                    tensor.unsqueeze(0).unsqueeze(0), size=(size, size), mode="nearest"
                ).squeeze(0).squeeze(0)
            return (tensor > 0.5).float().unsqueeze(0)
    except Exception:
        pass
    from PIL import Image

    if _is_path(value):
        msk = Image.open(value).convert("L")
    else:
        msk = value.convert("L") if hasattr(value, "convert") else Image.fromarray(value).convert("L")
    if size is not None:
        msk = msk.resize((size, size), resample=getattr(Image, "NEAREST", getattr(getattr(Image, "Resampling", object), "NEAREST", 0)))
    arr = __import__("numpy").array(msk)
    tensor = torch.from_numpy(arr).float()
    return (tensor > 127).float().unsqueeze(0)


class ImageMaskDataset(_TorchDataset if _TORCH_AVAILABLE else object):  # type: ignore[misc]
    """Dataset of image/mask pairs for segmentation training.

    ``images`` and ``masks`` may be lists of file paths, PIL images, numpy
    arrays, or torch tensors. They must have the same length.
    """

    def __init__(
        self,
        images: list[Any],
        masks: list[Any],
        image_size: int | None = None,
        normalize_mean: tuple[float, ...] = (0.485, 0.456, 0.406),
        normalize_std: tuple[float, ...] = (0.229, 0.224, 0.225),
        augment: bool = False,
    ) -> None:
        if not _TORCH_AVAILABLE:
            raise RuntimeError("torch is required for ImageMaskDataset")
        if len(images) != len(masks):
            raise ValueError("images and masks must have the same length")
        if len(images) == 0:
            raise ValueError("dataset must not be empty")
        self.images = list(images)
        self.masks = list(masks)
        self.image_size = image_size
        self.normalize_mean = torch.tensor(normalize_mean).view(3, 1, 1)
        self.normalize_std = torch.tensor(normalize_std).view(3, 1, 1)
        self.augment = augment

    def __len__(self) -> int:
        return len(self.images)

    def __getitem__(self, index: int) -> tuple[Any, Any]:
        image = _load_image(self.images[index], self.image_size)
        mask = _load_mask(self.masks[index], self.image_size)
        if self.augment and torch.rand(1).item() > 0.5:
            image = torch.flip(image, dims=[-1])
            mask = torch.flip(mask, dims=[-1])
        mean = self.normalize_mean.to(device=image.device, dtype=image.dtype)
        std = self.normalize_std.to(device=image.device, dtype=image.dtype)
        image = (image - mean) / std
        return image, mask


def load_image_mask_pairs(image_dir: Any, mask_dir: Any) -> tuple[list[str], list[str]]:
    """Collect aligned image/mask file paths from two directories."""
    from pathlib import Path

    img_dir = Path(image_dir)
    msk_dir = Path(mask_dir)
    if not img_dir.is_dir() or not msk_dir.is_dir():
        raise ValueError("image_dir and mask_dir must be directories")
    image_paths: list[str] = []
    mask_paths: list[str] = []
    for img_path in sorted(img_dir.iterdir()):
        if not img_path.is_file():
            continue
        if img_path.suffix.lower() not in {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".webp", ".bmp"}:
            continue
        mask_path = msk_dir / img_path.name
        if not mask_path.is_file():
            # try same stem with png
            candidates = list(msk_dir.glob(img_path.stem + ".*"))
            if not candidates:
                continue
            mask_path = candidates[0]
        image_paths.append(str(img_path))
        mask_paths.append(str(mask_path))
    if not image_paths:
        raise ValueError("no aligned image/mask pairs found")
    return image_paths, mask_paths