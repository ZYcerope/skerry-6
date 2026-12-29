from __future__ import annotations

import argparse
from pathlib import Path

from skerry6.config.settings import InspectionConfig
from skerry6.pipeline.runner import inspect_image


def main() -> int:
    parser = argparse.ArgumentParser(description="Inspect one image and write an evidence bundle.")
    parser.add_argument("image")
    parser.add_argument("--output", default="evidence.json")
    args = parser.parse_args()
    result = inspect_image(args.image, InspectionConfig(), output_path=Path(args.output))
    bundle = result.bundle
    print(f"bundle {bundle['bundle_id']} quality={bundle['quality']['status']} candidates={bundle['anomalies']['summary']['candidate_count']}")
    print(f"geospatial available={bundle['geospatial']['available']} reasons={bundle['geospatial']['reason_codes']}")
    print(f"evidence written to {result.output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
