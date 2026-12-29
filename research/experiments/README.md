# Experiment Record Policy

Each experiment note must contain:

- Question and hypothesis.
- Configuration and code revision.
- Dataset card and split manifest hash.
- Seed and deterministic settings.
- Hardware and runtime versions.
- Result with uncertainty.
- Limitations and next action.

## Current experiments

| Experiment | Status | Note |
|---|---|---|
| Reference baseline on synthetic crack fixture | Completed | Tests geometry and schema only; not accuracy evidence |
| Reference baseline CPU latency | Completed | See `docs/performance.md` |
| PyTorch compact U-Net training | Not started | No GPU, data, or training run |
| RF-DETR fine-tuning | Not started | No verified weights or domain dataset |
| Blood manifest parity | Blocked | Blood compiler absent |

Do not treat synthetic fixture metrics as real-world accuracy.
