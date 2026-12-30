from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

from skerry6.camera.live import run_live_camera


def test_run_live_camera_writes_annotated_frames(tmp_path: Path) -> None:
    source = tmp_path / "sequence"
    source.mkdir()
    for index in range(2):
        image = np.full((32, 40, 3), 120 + index * 20, dtype=np.uint8)
        Image.fromarray(image, mode="RGB").save(source / f"frame_{index:03d}.png")
    output = tmp_path / "live_output"
    summary = run_live_camera(source, output, max_frames=2, fps=10.0, prediction_steps=2)
    assert summary["frame_count"] == 2
    assert (output / "live_summary.json").is_file()
    assert (output / "live_frame_000000.png").is_file()
    assert (output / "live_frame_000001.png").is_file()
