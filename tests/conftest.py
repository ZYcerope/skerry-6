from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from PIL import Image


@pytest.fixture()
def crack_image() -> np.ndarray:
    rng = np.random.default_rng(7)
    image = np.full((480, 640, 3), 190, dtype=np.uint8)
    noise = rng.normal(0, 3, image.shape)
    image = np.clip(image.astype(np.float32) + noise, 0, 255).astype(np.uint8)
    image[60:420, 318:321] = 25
    return image


@pytest.fixture()
def smooth_image() -> np.ndarray:
    return np.full((480, 640, 3), 200, dtype=np.uint8)


@pytest.fixture()
def crack_png(tmp_path: Path, crack_image: np.ndarray) -> Path:
    path = tmp_path / "crack.png"
    Image.fromarray(crack_image, mode="RGB").save(path)
    return path


def save_rgb(array: np.ndarray, path: Path, *, format_name: str | None = None) -> Path:
    Image.fromarray(array, mode="RGB").save(path, format=format_name)
    return path


def make_calibration_payload(**overrides: object) -> dict[str, object]:
    payload: dict[str, object] = {
        "calibration_id": "cam_front_01",
        "camera_make": "Synthetic",
        "camera_model": "TestCam",
        "image_width": 640,
        "image_height": 480,
        "intrinsic_matrix": [[500.0, 0.0, 320.0], [0.0, 500.0, 240.0], [0.0, 0.0, 1.0]],
        "distortion_model": "plumb_bob",
        "distortion_coefficients": [0.01, -0.001, 0.0, 0.0],
        "board_columns": 9,
        "board_rows": 6,
        "square_size_m": 0.025,
        "calibration_image_count": 24,
        "reprojection": {"mean": 0.18, "median": 0.15, "p95": 0.35, "maximum": 0.6, "sample_count": 24},
        "status": "validated",
        "held_out_validation": True,
    }
    payload.update(overrides)
    return payload
