from __future__ import annotations

import argparse
import json
from pathlib import Path

from skerry6.camera.calibration import CameraCalibration
from skerry6.camera.geometry import ReferencePlane
from skerry6.camera.pose import RigidTransform
from skerry6.config.settings import InspectionConfig
from skerry6.geospatial.association import GeospatialContext
from skerry6.pipeline.runner import inspect_image


def main() -> int:
    parser = argparse.ArgumentParser(description="Inspect an image with a complete geospatial context.")
    parser.add_argument("image")
    parser.add_argument("calibration")
    parser.add_argument("--output", default="geospatial_evidence.json")
    args = parser.parse_args()
    calibration = CameraCalibration.model_validate(json.loads(Path(args.calibration).read_text(encoding="utf-8")))
    pose = RigidTransform.from_euler(0.0, 180.0, 0.0, (0.0, 0.0, 5.0))
    plane = ReferencePlane(origin=(0.0, 0.0, 0.0), normal=(0.0, 0.0, 1.0))
    context = GeospatialContext(calibration, pose, plane, "EPSG:32650", 0.5, "example_control_provenance", "EPSG:32650")
    result = inspect_image(args.image, InspectionConfig(), output_path=Path(args.output), geospatial_context=context)
    geospatial = result.bundle["geospatial"]
    print(json.dumps({"available": geospatial["available"], "status": geospatial["status"], "reason_codes": geospatial["reason_codes"], "crs": geospatial["crs"]}, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
