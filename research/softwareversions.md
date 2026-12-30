# Software Versions

## Tested environment for 0.2.24

| Component | Version | Source |
|---|---|---|
| Python | 3.12.3 | System interpreter in build sandbox; 3.15 is the configured target, not available locally |
| C++ compiler | g++ 13.3.0 (`-std=c++23`) | System compiler in build sandbox |
| NumPy | 2.6.0 | Installed from PyPI |
| Pillow | 13.0.0 | Installed from PyPI |
| Pydantic | 2.14.4 | Installed from PyPI |
| pytest | 9.2.0 | Installed from PyPI |
| Ruff | 0.17.8 | Installed from PyPI |
| mypy | 2.5.0 | Installed from PyPI |
| Rust | 1.101.0 | rustup stable in build sandbox |
| Cargo | 1.101.0 | rustup stable in build sandbox |
| PyO3 | 0.23.5 | Cargo.lock |
| Maturin | current release | Installed from PyPI |

## Not installed or not verified in the build sandbox

| Component | Dated target from specification | Status |
|---|---|---|
| Python | 3.15.3 | Configured target in classifiers, Ruff/mypy, CI matrix, and release/security workflows; not available in sandbox; local validation ran on 3.12.3; package requires >=3.11 |
| PyTorch | 2.16.0 | Not installed; U-Net architecture untested at runtime |
| OpenCV | 5.1.0 | Not installed; no OpenCV path used |
| GDAL | 3.13.4 | Not installed; geospatial core uses pure Python and optional pyproj |
| PyAV | not specified | Not installed; video file decode path untested |
| PyProj | not specified | Not installed; only built-in transforms executed |
| Blood | 0.0.26 | Compiler not installed; experiment unverified |
| ONNX Runtime | not specified | Not installed; export not executed |

## External references checked

- Python release schedule: https://devguide.python.org/versions/ lists Python 3.15.0 scheduled for October 2026. A specific 3.15.3 release was not verified by the web search snapshot.
- C++ status: https://isocpp.org/std/status and the GCC 13.3 standards page (https://gcc.gnu.org/onlinedocs/gcc-13.3.0/gcc/Standards.html) list C++23 as the latest published standard verified here. GCC 13.3 supports `-std=c++23`, not C++26.
- Python/C++ boundary: the ctypes documentation (https://docs.python.org/3/library/ctypes.html) favors batching work and passing contiguous buffers instead of one call per object. `skerry6_greedy_assign` already sends the full frame assignment in one call.

## Policy

Use the newest jointly supported runtime only after the complete dependency matrix passes. Record any deviation in this file before a tagged release.
