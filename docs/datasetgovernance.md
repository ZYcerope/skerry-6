# Dataset Governance

## Rules

- Every dataset requires a card before it enters a training or evaluation manifest.
- License must be verified at the official host, not an aggregator.
- Non-commercial licenses are prohibited for commercial training.
- Datasets with unclear rights are blocked by failure-closed behavior.
- No dataset images or weights are committed to Git.
- Private site imagery requires authorization and must not enter public fixtures.

## Card fields

Identifier, name, publisher, source URL, DOI, version, retrieval date, license identifier and URL, commercial use status, redistribution status, attribution, capture devices, annotation type, label schema, known limitations, split method, manifest hash, privacy review, review date, local verification flag.

## Commercial status values

| Status | Meaning |
|---|---|
| `approved` | Allowlisted license and completed privacy review |
| `conditional` | Approved only after specific checks |
| `prohibited` | Non-commercial or no commercial rights |
| `unknown` | Blocked by default |

## Splits

Splits must be grouped by site, structure, acquisition session, or camera. `validate_grouped_split` reports leaking groups and raises on leakage for commercial manifests.

## Integrity

`datasets/integrity.py` checks exact duplicates by SHA-256 and near duplicates with an 8x8 average hash. These are screening tools, not proof of generalization.

## Current register

See `research/datasetregister.md`.
