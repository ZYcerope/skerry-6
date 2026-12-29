from __future__ import annotations

import math
from typing import Any

from skerry6.runtime import cppbridge
from skerry6.utils.errors import InputValidationError, ResourceLimitError

Box = tuple[float, float, float, float]


def _validate_box(box: Box, *, stage: str) -> Box:
    if len(box) != 4:
        raise InputValidationError("box must have four coordinates", stage=stage)
    values = tuple(float(v) for v in box)
    if not all(math.isfinite(v) for v in values):
        raise InputValidationError("box coordinates must be finite", stage=stage)
    if values[2] <= values[0] or values[3] <= values[1]:
        raise InputValidationError("box must have positive area", stage=stage)
    return (values[0], values[1], values[2], values[3])


def _intersects(a: Box, b: Box) -> bool:
    return a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3]


class BruteForceBoxIndex:
    def __init__(self) -> None:
        self._items: dict[int, Box] = {}

    @property
    def backend(self) -> str:
        return "python"

    def add(self, item_id: int, box: Box) -> None:
        if item_id in self._items:
            raise InputValidationError("item_id is already indexed", stage="spatialindex", details={"item_id": item_id})
        self._items[item_id] = _validate_box(box, stage="spatialindex")

    def remove(self, item_id: int) -> None:
        if item_id not in self._items:
            raise KeyError(item_id)
        del self._items[item_id]

    def __len__(self) -> int:
        return len(self._items)

    def _candidates(self, query: Box) -> list[int]:
        return [item_id for item_id, box in self._items.items() if _intersects(query, box)]

    def query(self, box: Box, *, expansion: float = 0.0) -> list[int]:
        validated = _validate_box(box, stage="spatialindex")
        if not math.isfinite(expansion) or expansion < 0.0:
            raise InputValidationError("expansion must not be negative", stage="spatialindex")
        query = (validated[0] - expansion, validated[1] - expansion, validated[2] + expansion, validated[3] + expansion)
        return sorted(self._candidates(query))

    def stats(self) -> dict[str, Any]:
        return {"items": len(self._items), "backend": self.backend}


class GridBoxIndex(BruteForceBoxIndex):
    def __init__(self, cell_size: float = 64.0, *, max_query_cells: int = 100_000, prefer_native: bool = True) -> None:
        super().__init__()
        if not math.isfinite(cell_size) or cell_size <= 0.0:
            raise InputValidationError("cell_size must be positive and finite", stage="spatialindex")
        if max_query_cells < 1:
            raise InputValidationError("max_query_cells must be at least 1", stage="spatialindex")
        self.cell_size = float(cell_size)
        self.max_query_cells = max_query_cells
        self._cells: dict[tuple[int, int], set[int]] = {}
        self._item_cells: dict[int, list[tuple[int, int]]] = {}
        self._native: Any | None = None
        if prefer_native and cppbridge.cpp_available():
            self._native = cppbridge.index_create(self.cell_size, self.max_query_cells)

    @property
    def backend(self) -> str:
        return "cpp" if self._native is not None else "python"

    def __del__(self) -> None:
        handle = getattr(self, "_native", None)
        if handle is not None:
            cppbridge.index_destroy(handle)
            self._native = None

    def _cell_range(self, box: Box) -> tuple[int, int, int, int]:
        return (
            math.floor(box[0] / self.cell_size),
            math.floor(box[1] / self.cell_size),
            math.floor(box[2] / self.cell_size),
            math.floor(box[3] / self.cell_size),
        )

    def _cells_for(self, box: Box) -> list[tuple[int, int]]:
        x0, y0, x1, y1 = self._cell_range(box)
        width = x1 - x0 + 1
        height = y1 - y0 + 1
        if width <= 0 or height <= 0 or width > self.max_query_cells or height > self.max_query_cells or width * height > self.max_query_cells:
            raise ResourceLimitError("box spans too many index cells", stage="spatialindex", details={"max_query_cells": self.max_query_cells})
        return [(cx, cy) for cx in range(x0, x1 + 1) for cy in range(y0, y1 + 1)]

    def add(self, item_id: int, box: Box) -> None:
        if item_id in self._items:
            raise InputValidationError("item_id is already indexed", stage="spatialindex", details={"item_id": item_id})
        validated = _validate_box(box, stage="spatialindex")
        if self._native is not None:
            try:
                cppbridge.index_add(self._native, item_id, validated)
            except RuntimeError as exc:
                raise ResourceLimitError("box spans too many index cells", stage="spatialindex", details={"max_query_cells": self.max_query_cells}) from exc
            except ValueError as exc:
                raise InputValidationError(str(exc), stage="spatialindex") from exc
            self._items[item_id] = validated
            return
        cells = self._cells_for(validated)
        self._items[item_id] = validated
        self._item_cells[item_id] = cells
        for cell in cells:
            self._cells.setdefault(cell, set()).add(item_id)

    def remove(self, item_id: int) -> None:
        if item_id not in self._items:
            raise KeyError(item_id)
        if self._native is not None:
            cppbridge.index_remove(self._native, item_id)
            del self._items[item_id]
            return
        cells = self._item_cells.get(item_id)
        del self._items[item_id]
        if cells is not None:
            for cell in cells:
                bucket = self._cells.get(cell)
                if bucket is None:
                    continue
                bucket.discard(item_id)
                if not bucket:
                    del self._cells[cell]
            del self._item_cells[item_id]

    def _candidates(self, query: Box) -> list[int]:
        if self._native is not None:
            try:
                return cppbridge.index_query(self._native, query, 0.0)
            except RuntimeError as exc:
                raise ResourceLimitError("box spans too many index cells", stage="spatialindex", details={"max_query_cells": self.max_query_cells}) from exc
        found: set[int] = set()
        for cell in self._cells_for(query):
            bucket = self._cells.get(cell)
            if bucket:
                found.update(bucket)
        return [item_id for item_id in found if _intersects(query, self._items[item_id])]

    def stats(self) -> dict[str, Any]:
        if self._native is not None:
            items, cells, cell_size = cppbridge.index_stats(self._native)
            return {"items": items, "cells": cells, "cell_size": cell_size, "backend": self.backend}
        return {"items": len(self._items), "cells": len(self._cells), "cell_size": self.cell_size, "backend": self.backend}
