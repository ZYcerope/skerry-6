# Research Register

All entries below are recorded from the 2026-12-29 specification source index. Re-check each official page before pinning a version or making a new claim. This file is a register, not proof of Skerry-6 performance.

## Models and architectures

### RF-DETR: Real-Time Detection Transformer

- Venue: ICLR 2026, arXiv:2511.09554.
- Repository: https://github.com/roboflow/rf-detr
- Research question: can a lightweight specialist detection transformer reach real-time latency while preserving accuracy?
- Relevance: primary detector family and license split between Apache-2.0 and Roboflow Platform Model License variants.
- Decision: adapter implemented, default variant restricted to Apache-2.0 variants; weights not downloaded.
- Limitation: COCO and RF100-VL benchmarks do not establish crack or construction-surface performance.

### SAM 2: Segment Anything in Images and Videos

- arXiv:2408.00714, repository https://github.com/facebookresearch/sam2
- Official repository states code, training code, and checkpoints are Apache-2.0.
- Relevance: optional promptable refinement and annotation assistance.
- Decision: planned optional, not bundled, not evaluated for edge latency or thin structures.

### Anomalib

- Repository: https://github.com/openvinotoolkit/anomalib
- Relevance: anomaly localization baselines such as EfficientAD, PatchCore, or PaDiM.
- Limitation: repository license does not establish license of imported weights or datasets.
- Decision: planned optional; each checkpoint needs its own audit.

### D-FINE

- Relevance: possible secondary detector comparison.
- Decision: deferred; code, weight, and fine-tuning licenses must be verified first.

## Datasets and domain studies

### Concrete Crack Segmentation Dataset

- Ozgenel, Caglar Firat (2019), Mendeley Data, DOI 10.17632/jwsn7tfbrp.1.
- Reported license: CC-BY-4.0.
- Decision: approved for research use after source verification; no data bundled.

### Image-PointClouds Multimodal Crack Segmentation Dataset

- Xu Xu (2025), Mendeley Data, DOI 10.17632/zs3t38sxds.1, published 2025-12-25.
- Reported license: CC-BY-4.0. Paired RGB and point clouds from Intel RealSense L515.
- Decision: card recorded; sensor distribution differs from aerial cameras.

### SDNET2018

- Institutional record: https://digitalcommons.usu.edu/all_datasets/48/
- Reported license: CC-BY-4.0. Patch-level crack labels from bridge decks, walls, and pavements.
- Limitation: patch labels are not pixel masks and controlled capture does not replace field imagery.

### MVTec AD

- Official page: https://www.mvtec.com/research-teaching/datasets/mvtec-ad
- License: CC-BY-NC-SA-4.0. Commercial use prohibited.
- Decision: excluded from commercial training and product evaluation.

### UAVid

- Reported non-commercial license (CC-BY-NC-SA-4.0).
- Decision: excluded from commercial training unless written permission is obtained.

### Critical review of CNN- and UAV-based bridge inspection

- Infrastructures, 2026, https://www.mdpi.com/2412-3811/11/12/462
- Relevance: documents dataset imbalance, environmental variability, cross-site generalization, annotation cost, uncertainty, and limited alignment with agency practice.
- Decision: used to justify cautious claims and external validation requirements.

## Toolchain references

| Component | Dated reference | Source |
|---|---|---|
| Python 3.15.3 | 2026-12-08 | https://www.python.org/downloads/release/python-3153/ |
| Rust 1.101.0 | 2026-12-24 | https://blog.rust-lang.org/2026/12/24/Rust-1.101.0/ |
| Blood 0.0.26 | 2026-12-28 | https://github.com/anomalyco/blood/releases/tag/v0.0.26 |
| PyTorch 2.16.0 | 2026-12-17 | https://dev-discuss.pytorch.org/t/pytorch-2-16-0-general-availability/3689 |
| OpenCV 5.1.0 | 2026-11-06 | https://opencv.org/opencv-5-1-gpu-inference-on-the-new-dnn-engine-numpy-style-broadcasting-and-a-3d-toolkit/ |
| GDAL 3.13.4 | 2026-12-11 | https://gdal.org/en/stable/download.html |
| PyO3 0.30.1 | 2026-10-14 | https://github.com/PyO3/pyo3/releases |
| Maturin 1.17.1 | 2026-12-25 | https://github.com/PyO3/maturin/releases |

Actual versions used in the 0.22.0 build environment are listed in `research/softwareversions.md`.

## Open research questions

- What recall and boundary F1 are achievable on thin cracks at inspection resolution?
- How much does site-grouped evaluation reduce apparent performance versus random patches?
- What is the measured p95 latency of RF-DETR Small on a named edge device at 640x640 and fp16?
- Does native Rust postprocessing reduce end-to-end latency on the measured workload?

## Thesis status

No thesis has been verified in this snapshot. The thesis research section is pending.
