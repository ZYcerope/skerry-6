from __future__ import annotations

import argparse
import json

from skerry6.io.imageinput import load_image
from skerry6.processing.framequality import assess_frame_quality


def main() -> int:
    parser = argparse.ArgumentParser(description="Assess image quality for inspection tasks.")
    parser.add_argument("image")
    args = parser.parse_args()
    image, asset = load_image(args.image)
    report = assess_frame_quality(image)
    print(
        json.dumps(
            {
                "asset": asset["asset_id"],
                "meaningful_observation": "quality is task-specific; review task_assessment",
                "quality": report,
            },
            indent=2,
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
