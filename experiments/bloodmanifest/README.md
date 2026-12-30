# Blood Manifest Experiment

Isolated experimental component for the Blood language. It validates small offline evidence-manifest fixtures and compares results with the Python reference implementation.

## Status

- Experimental and optional. Not imported by the `skerry6` Python package.
- Not required for installation, inference, geospatial work, or evidence export.
- Blood 0.0.26 (released 2026-12-28, pre-alpha) is the pinned compiler target.
- The Blood compiler is not installed in the build sandbox used for 0.2.23. The `.blood` sources have not been compiled or executed. The experiment is therefore marked **not verified**.

## Boundary

- No network access.
- No cryptographic or TLS modules.
- No model weights, camera devices, or structural safety decisions.
- Synthetic, non-sensitive JSON fixtures only.

## Files

| File | Purpose |
|---|---|
| `blood.toml` | Pinned compiler version, commit, flags, resource limits |
| `src/main.blood` | Entry point that reads one fixture path |
| `src/schema.blood` | Supported manifest fields |
| `src/validation.blood` | Deterministic required-field and enum checks |
| `tests/validation.blood` | Fixture-driven checks |
| `fixtures/` | Synthetic manifest cases |

## Fallback

`src/skerry6/evidence/manifests.py` and the Rust crate `skerry6core` remain the authoritative production implementations. `scripts/checkblood.sh` skips cleanly when the Blood compiler is absent and reports the skip as an explicit experimental status.
