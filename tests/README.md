# Tests

Automated checks for behavior, contracts, and performance-sensitive paths.

| Folder | Role |
|---|---|
| `unit/` | Fast tests for each module and feature |
| `integration/` | End-to-end image and video pipeline tests |
| `contract/` | Output and schema contract tests |
| `regression/` | Guard tests for earlier fixes |
| `fixtures/` | Local fixtures (ignored by Git) |

Run all tests with `PYTHONPATH=src:. pytest`.
