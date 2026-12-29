from __future__ import annotations

import importlib
from typing import Any

import numpy as np


def has_triton() -> bool:
    try:
        importlib.import_module("triton")
        importlib.import_module("torch")
    except Exception:
        return False
    return True


def normalize_chw_cpu(rgb: np.ndarray, mean: tuple[float, float, float], std: tuple[float, float, float]) -> np.ndarray:
    array = np.asarray(rgb)
    if array.ndim != 3 or array.shape[2] != 3:
        raise ValueError("rgb must have shape (height, width, 3)")
    if array.dtype != np.uint8:
        raise ValueError("rgb must have dtype uint8")
    if any(s <= 0.0 for s in std):
        raise ValueError("std values must be positive")
    scaled = array.astype(np.float32) / np.float32(255.0)
    mean_array = np.asarray(mean, dtype=np.float32)
    std_array = np.asarray(std, dtype=np.float32)
    normalized = (scaled - mean_array) / std_array
    return np.ascontiguousarray(np.transpose(normalized, (2, 0, 1)))


def normalize_chw_triton(rgb: np.ndarray, mean: tuple[float, float, float], std: tuple[float, float, float]) -> Any:
    if not has_triton():
        return normalize_chw_cpu(rgb, mean, std)
    import torch
    import triton
    import triton.language as tl

    @triton.jit
    def kernel(rgb_ptr, out_ptr, pixel_count, r_mean, r_inv, g_mean, g_inv, b_mean, b_inv, BLOCK: tl.constexpr):
        offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        mask = offsets < pixel_count
        base = offsets * 3
        red = tl.load(rgb_ptr + base, mask=mask, other=0).to(tl.float32) / 255.0
        green = tl.load(rgb_ptr + base + 1, mask=mask, other=0).to(tl.float32) / 255.0
        blue = tl.load(rgb_ptr + base + 2, mask=mask, other=0).to(tl.float32) / 255.0
        tl.store(out_ptr + offsets, (red - r_mean) * r_inv, mask=mask)
        tl.store(out_ptr + pixel_count + offsets, (green - g_mean) * g_inv, mask=mask)
        tl.store(out_ptr + 2 * pixel_count + offsets, (blue - b_mean) * b_inv, mask=mask)

    contiguous = np.ascontiguousarray(rgb)
    height, width, _ = contiguous.shape
    pixels = height * width
    device = torch.device("cuda")
    source = torch.from_numpy(contiguous).to(device)
    output = torch.empty((3, height, width), dtype=torch.float32, device=device)
    mean_values = tuple(float(v) for v in mean)
    inv_values = tuple(1.0 / float(v) for v in std)
    block = 256
    grid = (triton.cdiv(pixels, block),)
    kernel[grid](
        source,
        output,
        pixels,
        mean_values[0],
        inv_values[0],
        mean_values[1],
        inv_values[1],
        mean_values[2],
        inv_values[2],
        BLOCK=block,
    )
    return output
