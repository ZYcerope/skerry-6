# Native C++ Engine

This directory contains the optional C++23 engine used for box indexing and deterministic tracker assignment.

## Files

| Path | Purpose |
|---|---|
| `include/skerry6/boxindex.hpp` | Box, grid index, IoU, and matching interfaces |
| `src/boxindex.cpp` | Exact grid broad phase, IoU, and greedy assignment |
| `src/nativecpp.cpp` | C ABI loaded by `skerry6.runtime.cppbridge` with ctypes |

## Build

```bash
python scripts/buildcpp.py
```

The install step also attempts this build when `g++` or `clang++` exists. Output is `src/skerry6/_nativecpp.so` on Linux, with platform equivalents on macOS and Windows. The shared library is a build artifact and is not committed.

## Runtime behavior

- `GridBoxIndex` uses the C++ engine when available.
- `MultiObjectTracker` requests native matching by default and falls back to the Python grid index or brute force when native is disabled or unavailable.
- `SKERRY6_FORCE_PYTHON=1` forces the Python fallback.
- `skerry6 system info --json` reports the active box index and tracker backends.

## Verification

`tests/unit/test_cpp_native.py` verifies IoU, cell budget errors, parity between C++ grid, Python grid, and brute force, tracker parity across backends, zero-threshold behavior, and the forced Python fallback.
