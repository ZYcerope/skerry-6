# Licensing and dependency decisions (v0.2.25)

Project source license: PolyForm Noncommercial 1.0.0 (see LICENSE). Commercial use of the project source is not permitted. Third-party dependencies, model weights, and datasets keep their own licenses; no weight or dataset is relicensed by the project change. The PolyForm notice requirement is satisfied by keeping LICENSE and the Required Notice line with copies of the software.

## Runtime dependency inventory

| Component | Requirement | Status |
|---|---|---|
| Python | >=3.11, target 3.15 configured | Core; local validation on 3.12.3 only |
| NumPy | >=1.26 | Core; BSD-3-Clause |
| Pillow | >=10.0 | Core; HPND license |
| Pydantic | >=2.6 | Core; MIT |
| pyproj | optional extra `geospatial` | Not installed locally; MIT |
| PyTorch | optional extra `training` | Not installed locally; BSD-style |
| safetensors | optional extra `training` | Not installed locally; Apache-2.0 |
| ONNX / ONNX Runtime | optional extra `export` | Not installed locally; Apache-2.0 / MIT |
| rfdetr | optional extra `detection` | Not installed locally; Apache-2.0 package, variant weight licenses differ |
| pytest, ruff, mypy, hypothesis | development only | Present in local environment |
| Skerry-6 project source | LICENSE | PolyForm Noncommercial 1.0.0 only; commercial use is not permitted |
| C++ compiler | g++ 13.3.0, C++23 | Local build verified |
| Rust toolchain | pinned in `rust/rust-toolchain.toml` | Extension not installed in local run |

Optional accelerator implementations remain outside the required install: CUDA, TensorRT, OpenAI Triton, Mojo/MAX, and Blood. TensorRT has its own NVIDIA deployment terms and is not Apache-2.0. CUDA Toolkit reference is 13.5.0; TensorRT candidate is 11.5.1; Triton candidate is 3.9.0; Mojo/MAX candidate is 1.3.0 / MAX 26.8. None of these stacks was available or verified in the local sandbox.

## Model weight policy

- No model weights, checkpoints, compiled TensorRT engines, proprietary SDKs, or large generated artifacts are included in the source tree.
- Every model must have a manifest with code license, weight license, commercial status, optional checkpoint SHA-256, input contract, limitations, and calibration status.
- Excluded families: YOLO/Ultralytics tokens are rejected by manifest validation.
- RF-DETR Nano/Small/Medium/Large and RF-DETR-Seg are recorded as Apache-2.0 candidates. Optional detector sizes and NAS variants under a separate Roboflow Platform Model License are conditional and must not be used in a self-hosted commercial product without permission.
- DINOv3 is excluded from the default commercial set until legal review confirms the exact intended use and redistribution rights.
- SAM 2 is documented as an optional offline annotation tool; it is not wired into the inference path.
- anomalib method metadata marks license status as `verify_exact_release`; every imported model and weight must be reviewed for the exact release.
- Blood remains an isolated experiment with its own manifest; no core runtime path depends on it.

## Dataset decisions

- No dataset images are shipped.
- MVTec AD uses non-commercial Creative Commons terms; MVTec AD 2 terms also require review. Neither is added to a commercial training corpus.
- Public thesis, paper appendix, Kaggle mirror, or GitHub downloads do not automatically grant redistribution or commercial-training rights.
- Prefer internally captured, permissioned, well-annotated datasets with an annotation protocol, inter-annotator agreement sampling, and grouped splits by asset, location, capture session, camera, and time. Adjacent tiles from one source image must not be split across train and test.
- `scripts/checklicenses.py` audits model manifests and dataset cards; it is not a substitute for legal review.

## Generated evidence and reports

Evidence bundles include non-claims, model provenance, quality warnings, uncertainty, and human-review state. Benchmark reports are local artifacts under `benchmarks/results/` and are ignored by Git. Performance and accuracy claims are valid only for the named workload and hardware in each report.

## Internet test images (v0.2.25)

`scripts/testinternetimages.py` is an explicit, optional network test. It downloads only CC0, public domain, CC BY, or CC BY-SA thumbnails from Wikimedia Commons, excludes NC and ND licenses, stores attribution metadata in a local ignored report, and deletes the temporary images after processing. It does not add images to the repository or to any runtime path. The project itself is noncommercial under PolyForm Noncommercial 1.0.0.

Runtime license qualification lives in `src/skerry6/datasets/licensecheck.py` under allowlist version `1.0.0`: CC0, public domain, CC BY 2.0/2.5/3.0/4.0, and CC BY-SA 2.0/2.5/3.0/4.0. Names containing NC/ND/noncommercial/noderivatives, unknown names, and conflicting license URLs are rejected. The script runs this check on each downloaded image before processing, records the per-image decision (`qualified`, `reason`, `license_class`, `allowlist_version`, `source`), and reports aggregate qualification counts. The Wikimedia run uses standard 1920 px thumbnails and skips records whose original width is not larger than the requested thumbnail width because Wikimedia upload servers rate-limit original-file downloads.

Picsum mode of `scripts/testinternetimages.py` uses seeded Lorem Picsum thumbnails, which are served from Unsplash source photos under the Unsplash License. They are downloaded only for temporary robustness and latency testing, deleted after processing, not committed, and not shipped or used in any runtime path. The test report records this source label per image.
