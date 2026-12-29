from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image

from skerry6.cli import main
from skerry6.pipeline.runner import inspect_video
from skerry6.tracking.tracker import TrackerConfig


def _write_moving_frames(directory: Path, count: int) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(41)
    for index in range(count):
        image = np.clip(190.0 + rng.normal(0.0, 2.5, (480, 640, 3)), 0.0, 255.0).astype(np.uint8)
        x = 90 + index
        image[60:420, x : x + 3] = 22
        Image.fromarray(image, mode="RGB").save(directory / f"frame{index:03d}.png")


def test_video_pipeline_tracks_synthetic_moving_crack(tmp_path: Path):
    frames_dir = tmp_path / "frames"
    _write_moving_frames(frames_dir, 6)
    result = inspect_video(
        frames_dir,
        max_frames=6,
        tracker_config=TrackerConfig(iou_threshold=0.3, min_hits=2, max_misses=1),
    )
    assert result.frame_count == 6
    assert result.errors == []
    assert result.tracking is not None
    tracking = result.tracking
    assert tracking["enabled"] is True
    assert tracking["schema"] == "tracking_summary_v1"
    assert tracking["total_track_count"] == 1
    assert tracking["active_track_count"] == 1
    assert tracking["confirmed_track_count"] == 1
    assert tracking["index"]["index_backend"] in ("cpp", "python")
    track = tracking["tracks"][0]
    assert track["track_id"] == 1
    assert track["status"] == "confirmed"
    assert track["hits"] == 6
    assert track["misses"] == 0
    assert len(track["history"]) == 6
    assert track["velocity_px_per_s"][0] > 0.0
    assert [frame["track_ids"] for frame in result.frames] == [[1], [1], [1], [1], [1], [1]]
    assert all(frame["tracks"][0]["track_id"] == 1 for frame in result.frames)
    assert all(frame["dimensions"] == [640, 480] for frame in result.frames)


def test_cli_video_tracking_json_and_toggle(tmp_path: Path, capsys):
    frames_dir = tmp_path / "frames"
    _write_moving_frames(frames_dir, 4)
    rc = main(["--json", "inspect", "video", str(frames_dir), "--max-frames", "4", "--tracker-index", "grid"])
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["frame_count"] == 4
    assert payload["errors"] == []
    assert payload["tracking"]["enabled"] is True
    assert payload["tracking"]["index"]["index_backend"] == "python"
    assert payload["tracking"]["total_track_count"] == 1
    assert payload["tracking"]["tracks"][0]["hits"] == 4
    rc = main(["--json", "inspect", "video", str(frames_dir), "--max-frames", "2", "--no-tracking"])
    assert rc == 0
    disabled = json.loads(capsys.readouterr().out)
    assert disabled["tracking"]["enabled"] is False
    assert "tracks" not in disabled["frames"][0]
