from __future__ import annotations

import numpy as np

ORIENTATION_TRANSPOSE = {
    1: (False, False),
    2: (False, True),
    3: (True, True),
    4: (True, False),
    5: (False, False),
    6: (False, False),
    7: (True, True),
    8: (True, False),
}


def apply_orientation(array: np.ndarray, orientation: int) -> np.ndarray:
    if orientation == 1:
        return array.copy()
    if orientation == 2:
        return np.fliplr(array).copy()
    if orientation == 3:
        return np.rot90(array, 2).copy()
    if orientation == 4:
        return np.flipud(array).copy()
    transpose_axes = (1, 0, 2) if array.ndim == 3 else (1, 0)
    if orientation == 5:
        return np.transpose(array, transpose_axes).copy()
    if orientation == 6:
        return np.rot90(array, 3).copy()
    if orientation == 7:
        return np.rot90(np.transpose(array, transpose_axes), 2).copy()
    if orientation == 8:
        return np.rot90(array, 1).copy()
    return array.copy()


def oriented_dimensions(width: int, height: int, orientation: int) -> tuple[int, int]:
    if orientation in (5, 6, 7, 8):
        return height, width
    return width, height
