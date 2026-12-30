from __future__ import annotations

import ctypes
import os
import sys
from pathlib import Path
from typing import Any

_LIB: Any | None = None
_PROBED = False

Box = tuple[float, float, float, float]
_DOUBLE4 = ctypes.c_double * 4


def _library_name() -> str:
    if sys.platform == "win32":
        return "_nativecpp.dll"
    if sys.platform == "darwin":
        return "_nativecpp.dylib"
    return "_nativecpp.so"


def _configure(lib: Any) -> None:
    lib.skerry6_backend_name.restype = ctypes.c_char_p
    lib.skerry6_version.argtypes = [ctypes.c_char_p, ctypes.c_int]
    lib.skerry6_version.restype = ctypes.c_int
    lib.skerry6_box_iou.argtypes = [ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double)]
    lib.skerry6_box_iou.restype = ctypes.c_int
    lib.skerry6_index_create.argtypes = [ctypes.c_double, ctypes.c_longlong, ctypes.POINTER(ctypes.c_int)]
    lib.skerry6_index_create.restype = ctypes.c_void_p
    lib.skerry6_index_destroy.argtypes = [ctypes.c_void_p]
    lib.skerry6_index_destroy.restype = None
    lib.skerry6_index_add.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.POINTER(ctypes.c_double)]
    lib.skerry6_index_add.restype = ctypes.c_int
    lib.skerry6_index_remove.argtypes = [ctypes.c_void_p, ctypes.c_int]
    lib.skerry6_index_remove.restype = ctypes.c_int
    lib.skerry6_index_query.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_double),
        ctypes.c_double,
        ctypes.POINTER(ctypes.POINTER(ctypes.c_int)),
        ctypes.POINTER(ctypes.c_int),
    ]
    lib.skerry6_index_query.restype = ctypes.c_int
    lib.skerry6_free_ints.argtypes = [ctypes.c_void_p]
    lib.skerry6_free_ints.restype = None
    lib.skerry6_free_doubles.argtypes = [ctypes.c_void_p]
    lib.skerry6_free_doubles.restype = None
    lib.skerry6_component_stats.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.POINTER(ctypes.c_int32)),
        ctypes.POINTER(ctypes.POINTER(ctypes.c_int32)),
        ctypes.POINTER(ctypes.POINTER(ctypes.c_double)),
        ctypes.POINTER(ctypes.c_int),
    ]
    lib.skerry6_component_stats.restype = ctypes.c_int
    lib.skerry6_rle_encode.argtypes = [ctypes.c_void_p, ctypes.c_longlong, ctypes.POINTER(ctypes.POINTER(ctypes.c_int32)), ctypes.POINTER(ctypes.c_int)]
    lib.skerry6_rle_encode.restype = ctypes.c_int
    lib.skerry6_quality_metrics.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.POINTER(ctypes.c_double), ctypes.c_int]
    lib.skerry6_quality_metrics.restype = ctypes.c_int
    lib.skerry6_surface_probability.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_double, ctypes.c_void_p, ctypes.c_int]
    lib.skerry6_surface_probability.restype = ctypes.c_int
    lib.skerry6_index_stats.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_longlong),
        ctypes.POINTER(ctypes.c_longlong),
        ctypes.POINTER(ctypes.c_double),
    ]
    lib.skerry6_index_stats.restype = ctypes.c_int
    lib.skerry6_greedy_assign.argtypes = [
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_int),
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_double),
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_longlong,
        ctypes.POINTER(ctypes.POINTER(ctypes.c_int)),
        ctypes.POINTER(ctypes.POINTER(ctypes.c_double)),
        ctypes.POINTER(ctypes.c_int),
    ]
    lib.skerry6_greedy_assign.restype = ctypes.c_int


def _load() -> Any | None:
    global _LIB, _PROBED
    if _PROBED:
        return _LIB
    _PROBED = True
    if os.environ.get("SKERRY6_FORCE_PYTHON", "").lower() in ("1", "true", "yes"):
        return None
    if os.environ.get("SKERRY6_DISABLE_CPP", "").lower() in ("1", "true", "yes"):
        return None
    library_path = Path(__file__).resolve().parents[1] / _library_name()
    if not library_path.is_file():
        return None
    try:
        lib = ctypes.CDLL(str(library_path))
        _configure(lib)
        if lib.skerry6_backend_name() != b"cpp":
            return None
        _LIB = lib
    except Exception:
        return None
    return _LIB


def cpp_available() -> bool:
    return _load() is not None


def cpp_version() -> str | None:
    lib = _load()
    if lib is None:
        return None
    buffer = ctypes.create_string_buffer(32)
    lib.skerry6_version(buffer, 32)
    return buffer.value.decode("ascii")


def _error(status: int, *, not_found: bool = False) -> Exception:
    if status == 4:
        return RuntimeError("box spans too many index cells")
    if status == 3 and not_found:
        return KeyError("box index item not found")
    if status == 1 or status == 2:
        return ValueError("invalid box index operation")
    if status == 6:
        return MemoryError("native C++ allocation failed")
    return RuntimeError(f"native C++ operation failed with status {status}")


def cpp_box_iou(a: Box, b: Box) -> float | None:
    lib = _load()
    if lib is None:
        return None
    first = _DOUBLE4(*a)
    second = _DOUBLE4(*b)
    out = ctypes.c_double(0.0)
    status = lib.skerry6_box_iou(first, second, ctypes.byref(out))
    if status != 0:
        raise _error(status)
    return float(out.value)


def index_create(cell_size: float, max_query_cells: int) -> Any | None:
    lib = _load()
    if lib is None:
        return None
    status = ctypes.c_int(0)
    handle = lib.skerry6_index_create(float(cell_size), int(max_query_cells), ctypes.byref(status))
    if not handle or status.value != 0:
        raise _error(int(status.value))
    return handle


def index_destroy(handle: Any) -> None:
    lib = _load()
    if lib is not None and handle:
        lib.skerry6_index_destroy(handle)


def index_add(handle: Any, item_id: int, box: Box) -> None:
    lib = _load()
    if lib is None:
        raise RuntimeError("C++ index is not available")
    values = _DOUBLE4(*box)
    status = lib.skerry6_index_add(handle, int(item_id), values)
    if status != 0:
        raise _error(status)


def index_remove(handle: Any, item_id: int) -> None:
    lib = _load()
    if lib is None:
        raise RuntimeError("C++ index is not available")
    status = lib.skerry6_index_remove(handle, int(item_id))
    if status != 0:
        raise _error(status, not_found=True)


def index_query(handle: Any, box: Box, expansion: float = 0.0) -> list[int]:
    lib = _load()
    if lib is None:
        raise RuntimeError("C++ index is not available")
    values = _DOUBLE4(*box)
    out_items = ctypes.POINTER(ctypes.c_int)()
    out_count = ctypes.c_int(0)
    status = lib.skerry6_index_query(handle, values, float(expansion), ctypes.byref(out_items), ctypes.byref(out_count))
    if status != 0:
        raise _error(status)
    count = int(out_count.value)
    if count == 0:
        return []
    try:
        return [int(out_items[index]) for index in range(count)]
    finally:
        lib.skerry6_free_ints(out_items)


def index_stats(handle: Any) -> tuple[int, int, float]:
    lib = _load()
    if lib is None:
        raise RuntimeError("C++ index is not available")
    items = ctypes.c_longlong(0)
    cells = ctypes.c_longlong(0)
    cell_size = ctypes.c_double(0.0)
    status = lib.skerry6_index_stats(handle, ctypes.byref(items), ctypes.byref(cells), ctypes.byref(cell_size))
    if status != 0:
        raise _error(status)
    return int(items.value), int(cells.value), float(cell_size.value)


def _int_array(values: list[int]) -> Any:
    if not values:
        return None
    return (ctypes.c_int * len(values))(*values)


def _box_array(boxes: list[Box]) -> Any:
    if not boxes:
        return None
    flat = [float(value) for box in boxes for value in box]
    return (ctypes.c_double * len(flat))(*flat)


def greedy_assign(
    track_ids: list[int],
    track_boxes: list[Box],
    track_classes: list[int],
    det_classes: list[int],
    det_boxes: list[Box],
    class_aware: bool,
    iou_threshold: float,
    cell_size: float,
    max_cells: int,
) -> list[tuple[int, int, float]] | None:
    lib = _load()
    if lib is None:
        return None
    track_ids_array = _int_array(track_ids)
    track_boxes_array = _box_array(track_boxes)
    track_classes_array = _int_array(track_classes)
    det_classes_array = _int_array(det_classes)
    det_boxes_array = _box_array(det_boxes)
    out_pairs = ctypes.POINTER(ctypes.c_int)()
    out_ious = ctypes.POINTER(ctypes.c_double)()
    out_count = ctypes.c_int(0)
    status = lib.skerry6_greedy_assign(
        track_ids_array,
        track_boxes_array,
        track_classes_array,
        len(track_ids),
        det_classes_array,
        det_boxes_array,
        len(det_classes),
        1 if class_aware else 0,
        float(iou_threshold),
        float(cell_size),
        int(max_cells),
        ctypes.byref(out_pairs),
        ctypes.byref(out_ious),
        ctypes.byref(out_count),
    )
    if status != 0:
        raise _error(status)
    count = int(out_count.value)
    if count == 0:
        return []
    try:
        return [
            (int(out_pairs[index * 2]), int(out_pairs[index * 2 + 1]), float(out_ious[index]))
            for index in range(count)
        ]
    finally:
        lib.skerry6_free_ints(out_pairs)
        lib.skerry6_free_doubles(out_ious)


def cpp_component_stats(
    binary: Any,
    probability: Any | None,
    *,
    include_labels: bool = True,
) -> tuple[Any, list[tuple[int, int, int, int, int, int]], list[float]] | None:
    import numpy as np

    lib = _load()
    if lib is None:
        return None
    mask = np.ascontiguousarray(binary, dtype=np.uint8)
    if mask.ndim != 2 or mask.shape[0] <= 0 or mask.shape[1] <= 0:
        return None
    height, width = int(mask.shape[0]), int(mask.shape[1])
    probability_ptr: Any = None
    probability_array: Any = None
    if probability is not None:
        probability_array = np.ascontiguousarray(probability, dtype=np.float32)
        if probability_array.shape != (height, width):
            return None
        probability_ptr = probability_array.ctypes.data
    labels_ptr = ctypes.POINTER(ctypes.c_int32)()
    stats_ptr = ctypes.POINTER(ctypes.c_int32)()
    scores_ptr = ctypes.POINTER(ctypes.c_double)()
    count = ctypes.c_int(0)
    status = lib.skerry6_component_stats(
        mask.ctypes.data,
        width,
        height,
        probability_ptr,
        ctypes.byref(labels_ptr) if include_labels else None,
        ctypes.byref(stats_ptr),
        ctypes.byref(scores_ptr),
        ctypes.byref(count),
    )
    if status != 0:
        raise _error(status)
    try:
        labels: Any = None
        if include_labels:
            total_labels = height * width
            labels = np.ctypeslib.as_array(labels_ptr, shape=(total_labels,)).reshape(height, width).copy()
        component_count = int(count.value)
        stats: list[tuple[int, int, int, int, int, int]] = []
        if component_count > 0:
            raw_stats = np.ctypeslib.as_array(stats_ptr, shape=(component_count * 7,))
            for index in range(component_count):
                base = index * 7
                stats.append(
                    (
                        int(raw_stats[base]),
                        int(raw_stats[base + 1]),
                        int(raw_stats[base + 2]),
                        int(raw_stats[base + 3]),
                        int(raw_stats[base + 4]),
                        int(raw_stats[base + 5]),
                    )
                )
        scores: list[float] = []
        if component_count > 0:
            raw_scores = np.ctypeslib.as_array(scores_ptr, shape=(component_count,))
            scores = [float(value) for value in raw_scores.tolist()]
        return labels, stats, scores
    finally:
        if include_labels:
            lib.skerry6_free_ints(labels_ptr)
        lib.skerry6_free_ints(stats_ptr)
        lib.skerry6_free_doubles(scores_ptr)


def cpp_rle_counts(flat: Any) -> list[int] | None:
    import numpy as np

    lib = _load()
    if lib is None:
        return None
    values = np.ascontiguousarray(flat, dtype=np.uint8).reshape(-1)
    if values.size == 0:
        return None
    counts_ptr = ctypes.POINTER(ctypes.c_int32)()
    count = ctypes.c_int(0)
    status = lib.skerry6_rle_encode(values.ctypes.data, int(values.size), ctypes.byref(counts_ptr), ctypes.byref(count))
    if status != 0:
        raise _error(status)
    try:
        total = int(count.value)
        if total <= 0:
            return []
        array = np.ctypeslib.as_array(counts_ptr, shape=(total,))
        return [int(value) for value in array.tolist()]
    finally:
        lib.skerry6_free_ints(counts_ptr)


def cpp_quality_signals(rgb: Any) -> list[float] | None:
    import numpy as np

    lib = _load()
    if lib is None:
        return None
    image = np.ascontiguousarray(rgb, dtype=np.uint8)
    if image.ndim != 3 or image.shape[2] != 3 or image.shape[0] <= 0 or image.shape[1] <= 0:
        return None
    height, width = int(image.shape[0]), int(image.shape[1])
    output = (ctypes.c_double * 16)()
    status = lib.skerry6_quality_metrics(image.ctypes.data, width, height, output, 16)
    if status != 0:
        raise _error(status)
    return [float(value) for value in output]


def cpp_surface_probability(rgb: Any, window: int, sensitivity: float) -> Any | None:
    import numpy as np

    lib = _load()
    if lib is None:
        return None
    image = np.ascontiguousarray(rgb, dtype=np.uint8)
    if image.ndim != 3 or image.shape[2] != 3 or image.shape[0] <= 0 or image.shape[1] <= 0:
        return None
    height, width = int(image.shape[0]), int(image.shape[1])
    output = np.zeros((height, width), dtype=np.float32)
    status = lib.skerry6_surface_probability(image.ctypes.data, width, height, int(window), float(sensitivity), output.ctypes.data, int(output.size))
    if status != 0:
        raise _error(status)
    return output
