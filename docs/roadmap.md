# Roadmap Beyond 0.2.20

Milestones require an acceptance test, a license plan, and measurable benefit.

| Candidate direction | Reason | Acceptance test | License need |
|---|---|---|---|
| Exact RF-DETR Small evaluation | Primary detector baseline | Held-out site mAP and p95 latency on named device | Verify weights and dataset |
| Native Rust postprocessing | Postprocessing is the slowest measured stage | Parity tests and measured end-to-end improvement | None |
| Trained compact U-Net baseline | Thin crack segmentation | Held-out site Dice, boundary F1, false positives per megapixel | Licensed crack masks |
| Confidence calibration | Scores are not probabilities | ECE report on validation split | None |
| PyAV video tests in CI | Video path unverified without PyAV | Bounded decode integration test | None |
| ONNX export parity | Portable deployment | Output parity within tolerance against eager | Optional package |
| TensorRT backend | Edge acceleration | Named device p95 and accuracy regression | Optional package |
| Thermal and depth adapters | New modalities | Calibration schema, units, validation suite | Per-device docs |
| Point-cloud association | Multimodal inspection | Registration and uncertainty tests | Dataset license |
| Blood compiler verification | Experimental adoption gate | Parity with Python and Rust under pinned compiler | None |

Do not promote the maturity milestone to a stable release until the beta acceptance criteria are met with evidence.
