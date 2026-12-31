# Models

Reference baseline, neural adapters, and model governance.

| File | Role |
|---|---|
| `anomalyadapter.py` | Anomaly model adapter interface |
| `calibration.py` | Prediction calibration and reliability |
| `defectsegmenter.py` | Segmentation backend wrapper |
| `export.py` | Export contracts for TensorRT and other runtimes |
| `manifests.py` | Model manifest schema and validation |
| `modelprofile.py` | Model profile and requirement checks |
| `provenance.py` | Weight provenance and digest checks |
| `registry.py` | Model registry and manifest lookup |
| `rfdetradapter.py` | Optional RF-DETR detection adapter |
| `taxonomy.py` | Shared class labels and color mapping |
| `unetbaseline.py` | Compact U-Net, Dice loss, and reference surface baseline |
