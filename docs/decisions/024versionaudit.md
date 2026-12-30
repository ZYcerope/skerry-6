# Version audit 0.2.24

Date: 2026-12-30. Milestone: `01.0 BETA`. Schema version remains `1.0.0`.

## Scope

License change and expanded testing for Skerry-6. No product behavior was removed. The project source license moved from Apache-2.0 to PolyForm Noncommercial License 1.0.0. An explicit internet image test script and offline bulk synthetic tests were added. No images are committed or fetched at runtime.

## License change

- `LICENSE` now contains the official PolyForm Noncommercial License 1.0.0 plain text from `https://polyformproject.org/licenses/noncommercial/1.0.0.txt` plus `Required Notice: Copyright 2026 Skerry-6 Maintainer`.
- `NOTICE`, `README.md`, `pyproject.toml` (`PolyForm-Noncommercial-1.0.0`), `CITATION.cff`, `rust/Cargo.toml`, `docs/licensing.md`, `docs/modelcards.md`, and project-owned references updated.
- Third-party components, model weights, and datasets keep their own licenses; no third-party license was relicensed. Project code that embeds a default `code_license` value now reports `PolyForm-Noncommercial-1.0.0`.
- Commercial use of the project source is not permitted under PolyForm Noncommercial 1.0.0. This repository remains a noncommercial research and inspection project.

## Tests added

- `tests/unit/test_bulkimages.py`: 1,200 deterministically generated synthetic images through the quality gate, a 50-image determinism check, 24 full pipeline bundle completeness checks, and license consistency checks.
- `scripts/testinternetimages.py`: explicit optional network test with two sources:
  - `wikimedia` (default): Wikimedia Commons API with CC0, public domain, CC BY, and CC BY-SA filtering; NC and ND excluded; respectful pacing and backoff.
  - `picsum`: seeded Lorem Picsum thumbnails (Unsplash License) for generic internet robustness and latency testing.
- Images are stored in a temporary directory, processed, and deleted. Attribution metadata is kept only in the local ignored report under `benchmarks/results/`.

## Measured internet test results

These are robustness and wall-time measurements on 320 px thumbnails. They are not infrastructure defect accuracy results and they are not full-resolution image quality results.

### Seeded internet images (Lorem Picsum, `--source picsum`)

- Requested, downloaded, processed, failed: 1000 / 1000 / 1000 / 0.
- Elapsed: 78.87 s total. Per-image pipeline latency: mean 78.10 ms, p50 72.95 ms, p95 128.03 ms, p99 170.48 ms, max 229.45 ms.
- All 1000 images received `request_recapture` because 320x240 thumbnails are below the configured thin-surface resolution threshold (`low_resolution`, `low_resolution_for_thin_surface` on all 1000). Other warnings: uneven illumination 815, high noise 205, compression artifacts 182, glare 54, underexposed 24, likely blur 22, highlight clipping 21, overexposed 10, likely motion blur 9, shadow clipping 7.
- All 1000 source records are labeled `Unsplash License (Lorem Picsum)` in the local report. These generic photos are used only for robustness and latency testing.

### Wikimedia Commons open-license subset (partial)

- Before Wikimedia rate-limited the sandbox (HTTP 429), 289 candidates were found; 157 images downloaded and processed, 132 download failures were HTTP 429.
- Licenses of the 157 processed images: CC BY-SA 4.0 (37), CC0 (32), Public domain (28), CC BY-SA 2.0 (20), CC BY 2.0 (13), CC BY 4.0 (10), CC BY-SA 3.0 (10), CC BY 3.0 us (4), CC BY 3.0 (2), CC BY-SA 2.5 (1).
- Per-image latency: mean 142.12 ms, p50 113.69 ms, p95 352.46 ms, max 511.40 ms. All 157 were flagged `request_recapture` due to thumbnail resolution.
- The full 1,000-image Wikimedia run was not completed because of rate limiting. The script applies backoff and a 3-request search budget; run it only where external network use and Wikimedia policy allow.

## Verification performed

- Local environment: Python 3.12.3, g++ 13.3.0, Linux gVisor container CPU, no accelerator.
- `pytest`: see final run summary; Rust parity tests skipped because the Rust extension was not installed.
- `mypy` strict, `ruff`, `scripts/checktree.py`, `scripts/checklicenses.py`, `scripts/buildcpp.py`, and `git diff --check` executed.
- `scripts/benchmarkinspection.py . 15 3` regenerated the local synthetic stage report for version `0.2.24`.
- `scripts/testinternetimages.py . --source picsum --count 1000 --workers 10` completed; partial Wikimedia run preserved locally as `benchmarks/results/internetimagestest_wikimedia_partial.json`.

## Not verified or limitations

- No full-resolution field imagery, licensed infrastructure dataset, trained weights, GPU stacks, Rust extension, or Python 3.15 runtime was tested.
- Internet image taps are low-resolution thumbnails; quality recommendations mostly reflect thumbnail resolution, not original camera capture quality. The internet test does not establish model accuracy, defect recall, or real-world performance.
- Network availability, external rate limits, and source terms can change; the internet script is optional and never part of the required test path or runtime pipeline.
