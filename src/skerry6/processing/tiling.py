from __future__ import annotations

from dataclasses import dataclass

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
