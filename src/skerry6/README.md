# skerry6 Package

The installable Python package: a fast, camera-first inspection and tracking engine with verifiable evidence output.

| Entry | Role |
|---|---|
| `cli.py` | Command-line interface for scan, live camera, train, benchmark, and system checks |
| `pipeline/` | Image and video orchestration |
| `processing/` | Quality gates, color, tiling, registration, and transforms |
| `vision/` | Detection, segmentation, measurements, and live overlays |
| `tracking/` | Multi-object tracking with velocity prediction |
| `camera/` | Calibration, distortion, pose, and live frame capture |
| `training/` | GPU-ready dataset, metrics, and trainer for segmentation models |
| `models/` | Reference baseline, U-Net, adapters, manifests, and registry |
| `evidence/` | Hashing, records, validation, and export |
| `datasets/` | Dataset manifests, splits, integrity, and license checks |
| `evaluation/` | Metrics and reports for every task |
| `geometry/` | Spatial box index backends |
| `geospatial/` | CRS, raster, survey, change, and trend helpers |
| `io/` | Image, video, metadata, and asset input |
| `runtime/` | Device selection, memory, buffers, and native bridges |
| `config/` | Defaults, schemas, and settings |
| `utils/` | Errors, logging, paths, and version helpers |
| `__init__.py` | Public package exports |
| `__main__.py` | Module entry point for `python -m skerry6` |
| `version.py` | Version constant |
| `py.typed` | Typed package marker |
