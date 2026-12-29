from __future__ import annotations

import argparse
import json
from pathlib import Path

from skerry6.config.settings import InspectionConfig
from skerry6.pipeline.runner import inspect_video


def main() -> int:
    parser = argparse.ArgumentParser(description="Process bounded video frames or an image sequence.")
    parser.add_argument("source")
    parser.add_argument("--stride", type=int, default=5)
    parser.add_argument("--max-frames", type=int, default=25)
    parser.add_argument("--output-dir", default=None)
    args = parser.parse_args()
    result = inspect_video(args.source, InspectionConfig(), output_dir=Path(args.output_dir) if args.output_dir else None, stride=args.stride, max_frames=args.max_frames)
    print(json.dumps({"source": result.source, "frame_count": result.frame_count, "frames": result.frames, "errors": result.errors}, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
