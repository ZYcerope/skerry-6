from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from skerry6.utils.errors import InputValidationError, ResourceLimitError


@dataclass(frozen=True)
class Tile:
    index: int
    x: int
    y: int
    width: int
    height: int

    @property
    def x_max(self) -> int:
        return self.x + self.width

    @property
    def y_max(self) -> int:
        return self.y + self.height


def _axis_starts(length: int, tile: int, overlap: int) -> list[int]:
    if length <= tile:
        return [0]
    step = tile - overlap
    starts = list(range(0, length - tile + 1, step))
    last = length - tile
    if starts[-1] != last:
        starts.append(last)
    return starts


def plan_tiles(width: int, height: int, tile_size: int, overlap: int, max_tiles: int = 256) -> list[Tile]:
    if width <= 0 or height <= 0:
        raise InputValidationError("image dimensions must be positive", stage="tiling")
    if tile_size <= 0:
        raise InputValidationError("tile_size must be positive", stage="tiling")
    if overlap < 0 or overlap >= tile_size:
        raise InputValidationError("overlap must be in [0, tile_size)", stage="tiling")
    if max_tiles <= 0:
        raise InputValidationError("max_tiles must be positive", stage="tiling")
    from skerry6.runtime.native import native_plan_tiles

    native_tiles = native_plan_tiles(width, height, tile_size, overlap, max_tiles)
    if native_tiles is not None:
        return [Tile(index=i, x=x, y=y, width=w, height=h) for i, x, y, w, h in native_tiles]
    x_starts = _axis_starts(width, tile_size, overlap)
    y_starts = _axis_starts(height, tile_size, overlap)
    count = len(x_starts) * len(y_starts)
    if count > max_tiles:
        raise ResourceLimitError("tile count exceeds max_tiles", stage="tiling", details={"tile_count": count, "max_tiles": max_tiles})
    tiles: list[Tile] = []
    index = 0
    for y in y_starts:
        for x in x_starts:
            tiles.append(Tile(index=index, x=x, y=y, width=min(tile_size, width - x), height=min(tile_size, height - y)))
            index += 1
    return tiles


def tile_coverage_mask(tiles: list[Tile], width: int, height: int) -> list[list[bool]]:
    grid = [[False] * width for _ in range(height)]
    for tile in tiles:
        for yy in range(tile.y, tile.y_max):
            row = grid[yy]
            for xx in range(tile.x, tile.x_max):
                row[xx] = True
    return grid


def map_box_to_source(box: tuple[float, float, float, float], tile: Tile, source_width: int, source_height: int) -> tuple[float, float, float, float]:
    x_min, y_min, x_max, y_max = box
    mapped = (
        min(max(x_min + tile.x, 0.0), float(source_width)),
        min(max(y_min + tile.y, 0.0), float(source_height)),
        min(max(x_max + tile.x, 0.0), float(source_width)),
        min(max(y_max + tile.y, 0.0), float(source_height)),
    )
    return mapped


def crop_tile(image: np.ndarray, tile: Tile) -> np.ndarray:
    height, width = int(image.shape[0]), int(image.shape[1])
    if tile.x < 0 or tile.y < 0 or tile.x_max > width or tile.y_max > height:
        raise InputValidationError("tile lies outside source image", stage="tiling", details={"tile": tile.index})
    return image[tile.y : tile.y_max, tile.x : tile.x_max].copy()


def tile_record(
    tile: Tile,
    source_width: int,
    source_height: int,
    *,
    overlap: int = 0,
    resize_scale: float = 1.0,
) -> dict[str, Any]:
    if source_width <= 0 or source_height <= 0:
        raise InputValidationError("source dimensions must be positive", stage="tiling")
    if resize_scale <= 0 or not np.isfinite(resize_scale):
        raise InputValidationError("resize_scale must be positive and finite", stage="tiling")
    return {
        "index": tile.index,
        "source_width": source_width,
        "source_height": source_height,
        "tile_origin_xy": [tile.x, tile.y],
        "crop_size_wh": [tile.width, tile.height],
        "overlap_px": overlap,
        "resize_scale": float(resize_scale),
        "valid_area": "full_tile_within_source",
        "valid_area_mask": {"type": "full_rectangle", "width": tile.width, "height": tile.height},
        "inverse_mapping": {
            "from": "tile_pixels",
            "to": "source_pixels",
            "x_source": f"tile_x / {float(resize_scale)} + {tile.x}",
            "y_source": f"tile_y / {float(resize_scale)} + {tile.y}",
            "source_x_offset": tile.x,
            "source_y_offset": tile.y,
            "source_to_tile_scale": float(resize_scale),
            "clamp": [0, source_width, 0, source_height],
        },
        "coordinate_convention": "xyxy_half_open_pixels",
    }


def tile_mask_to_source(
    tile_mask: np.ndarray,
    tile: Tile,
    source_shape: tuple[int, int] | tuple[int, int, int],
) -> np.ndarray:
    mask = np.asarray(tile_mask)
    if mask.ndim != 2:
        raise InputValidationError("tile mask must be two-dimensional", stage="tiling")
    height, width = int(source_shape[0]), int(source_shape[1])
    if tile.x < 0 or tile.y < 0 or tile.x_max > width or tile.y_max > height:
        raise InputValidationError("tile lies outside source image", stage="tiling")
    if mask.shape != (tile.height, tile.width):
        raise InputValidationError("tile mask shape does not match tile size", stage="tiling")
    output = np.zeros((height, width), dtype=mask.dtype)
    output[tile.y : tile.y_max, tile.x : tile.x_max] = mask
    return output


def reconstruct_tile_masks(
    tile_masks: list[tuple[Tile, np.ndarray]],
    canonical_size: tuple[int, int],
    *,
    mode: str = "max",
) -> np.ndarray:
    height, width = canonical_size
    if height <= 0 or width <= 0:
        raise InputValidationError("canonical size must be positive", stage="tiling")
    if not tile_masks:
        return np.zeros((height, width), dtype=np.float32)
    if mode not in ("max", "mean"):
        raise InputValidationError("mode must be max or mean", stage="tiling")
    accumulator = np.zeros((height, width), dtype=np.float64)
    counts = np.zeros((height, width), dtype=np.float64)
    peak = np.zeros((height, width), dtype=np.float64)
    for tile, mask in tile_masks:
        array = np.asarray(mask)
        if array.ndim != 2 or array.shape != (tile.height, tile.width):
            raise InputValidationError("tile mask shape does not match tile size", stage="tiling")
        if tile.x < 0 or tile.y < 0 or tile.x_max > width or tile.y_max > height:
            raise InputValidationError("tile lies outside canonical canvas", stage="tiling")
        region = (slice(tile.y, tile.y_max), slice(tile.x, tile.x_max))
        accumulator[region] += array.astype(np.float64)
        counts[region] += 1.0
        peak[region] = np.maximum(peak[region], array.astype(np.float64))
    if mode == "max":
        return peak.astype(np.float32)
    output = np.zeros((height, width), dtype=np.float64)
    covered = counts > 0
    output[covered] = accumulator[covered] / counts[covered]
    return output.astype(np.float32)


def tiles_covering_point(point_xy: tuple[float, float], tiles: list[Tile]) -> list[Tile]:
    x, y = float(point_xy[0]), float(point_xy[1])
    return [tile for tile in tiles if tile.x <= x < tile.x_max and tile.y <= y < tile.y_max]


def coverage_fraction(tiles: list[Tile], width: int, height: int) -> float:
    if width <= 0 or height <= 0:
        raise InputValidationError("image dimensions must be positive", stage="tiling")
    covered = np.zeros((height, width), dtype=bool)
    for tile in tiles:
        covered[max(0, tile.y) : min(height, tile.y_max), max(0, tile.x) : min(width, tile.x_max)] = True
    return float(np.count_nonzero(covered)) / float(width * height)


def blend_weights(tile: Tile, horizontal: bool, vertical: bool, overlap: int) -> list[list[float]]:
    weights: list[list[float]] = []
    for yy in range(tile.height):
        row: list[float] = []
        for xx in range(tile.width):
            weight = 1.0
            if overlap > 0:
                if horizontal and tile.x > 0 and xx < overlap:
                    weight = min(weight, (xx + 1) / (overlap + 1))
                if vertical and tile.y > 0 and yy < overlap:
                    weight = min(weight, (yy + 1) / (overlap + 1))
                if horizontal and tile.x > 0 and xx >= tile.width - overlap:
                    weight = min(weight, (tile.width - xx) / (overlap + 1))
                if vertical and tile.y > 0 and yy >= tile.height - overlap:
                    weight = min(weight, (tile.height - yy) / (overlap + 1))
            row.append(weight)
        weights.append(row)
    return weights
