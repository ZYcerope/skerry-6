from __future__ import annotations

from collections import deque
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from skerry6.config.settings import VideoLimits
from skerry6.evidence.hashing import sha256_file
from skerry6.processing.color import ensure_rgb
from skerry6.utils.errors import InputValidationError, ResourceLimitError

IMAGE_SEQUENCE_SUFFIXES = (".png", ".jpg", ".jpeg", ".tif", ".tiff", ".webp")


@dataclass(frozen=True)
class VideoFrame:
    frame_index: int
    presentation_time_s: float
    image_rgb: Any


def _decode_with_pyav(path: Path, limits: VideoLimits, stride: int) -> Iterator[VideoFrame]:
    try:
        import av
    except Exception as exc:
        raise InputValidationError(
            "video decoding requires the PyAV package; install av or supply an image sequence",
            stage="videoinput",
        ) from exc
    container = av.open(str(path))
    try:
        stream = container.streams.video[0]
        rate = float(stream.average_rate) if stream.average_rate else 0.0
        max_seconds = limits.max_duration_seconds
        selected = 0
        index = 0
        emitted = 0
        for frame in container.decode(stream):
            index += 1
            if index > limits.max_frames * stride:
                break
            timestamp = float(frame.time) if frame.time is not None else (index / rate if rate > 0 else float(index))
            if timestamp > max_seconds:
                break
            selected += 1
            if (selected - 1) % stride != 0:
                continue
            array = frame.to_ndarray(format="rgb24")
            yield VideoFrame(frame_index=index, presentation_time_s=round(timestamp, 6), image_rgb=ensure_rgb(array))
            emitted += 1
    finally:
        container.close()


def _discover_sequence(directory: Path) -> list[Path]:
    files = [p for p in sorted(directory.iterdir()) if p.is_file() and p.suffix.lower() in IMAGE_SEQUENCE_SUFFIXES]
    if not files:
        raise InputValidationError("no image sequence files found", stage="videoinput")
    return files


def decode_frames(path: str | Path, limits: VideoLimits | None = None, *, stride: int | None = None, max_frames: int | None = None) -> Iterator[VideoFrame]:
    settings = limits or VideoLimits()
    effective_stride = stride if stride is not None else settings.stride
    effective_max = max_frames if max_frames is not None else settings.max_frames
    if effective_stride <= 0:
        raise InputValidationError("stride must be positive", stage="videoinput")
    if effective_max <= 0:
        raise InputValidationError("max_frames must be positive", stage="videoinput")
    if effective_max > settings.max_frames:
        raise ResourceLimitError("max_frames exceeds configured limit", stage="videoinput")
    target = Path(path)
    if not target.exists():
        raise InputValidationError("video source does not exist", stage="videoinput", details={"name": target.name})
    if target.is_dir():
        from skerry6.io.imageinput import load_image

        files = _discover_sequence(target)
        emitted = 0
        for order, file_path in enumerate(files):
            if order % effective_stride != 0:
                continue
            if emitted >= effective_max:
                break
            image, _ = load_image(file_path)
            yield VideoFrame(frame_index=order, presentation_time_s=round(order / 30.0, 6), image_rgb=image)
            emitted += 1
        return
    for emitted, frame in enumerate(_decode_with_pyav(target, settings, effective_stride)):
        if emitted >= effective_max:
            break
        yield frame


def video_source_record(path: str | Path) -> dict[str, Any]:
    target = Path(path)
    if target.is_file():
        return {
            "source_name": target.name,
            "sha256": sha256_file(target),
            "kind": "video_file",
            "synchronization": "media_timeline_only_not_wall_clock",
        }
    return {"source_name": target.name, "sha256": None, "kind": "image_sequence", "synchronization": "ordinal_index_only_not_wall_clock"}


def timestamp_diagnostics(timestamps: list[float | None]) -> dict[str, Any]:
    missing = [index for index, value in enumerate(timestamps) if value is None]
    non_monotonic: list[int] = []
    duplicates: list[int] = []
    previous: float | None = None
    for index, value in enumerate(timestamps):
        if value is None:
            continue
        if previous is not None:
            if value < previous:
                non_monotonic.append(index)
            elif value == previous:
                duplicates.append(index)
        previous = value if previous is None else max(previous, value)
    return {
        "count": len(timestamps),
        "missing_indices": missing,
        "duplicate_indices": duplicates,
        "non_monotonic_indices": non_monotonic,
        "clean": not (missing or duplicates or non_monotonic),
        "synchronization": "media_timeline_only_not_wall_clock",
    }


def bounded_queue_depth(iterable: Iterator[VideoFrame], max_queue: int) -> list[VideoFrame]:
    if max_queue <= 0:
        raise InputValidationError("max_queue must be positive", stage="videoinput")
    window: deque[VideoFrame] = deque(maxlen=max_queue)
    for frame in iterable:
        window.append(frame)
    return list(window)
