# Optional accelerator track

This directory holds optional accelerator code for Skerry-6 0.2.23. The default installation and all core tests use the CPU path and do not import anything here.

| Track | Location | Status in 0.2.23 |
|---|---|---|
| CUDA C++ kernel sources | `cuda/` | Source only. Not compiled or tested. `nvcc`, CUDA 13.5.1, and an NVIDIA GPU are absent from the build environment. |
| Triton kernel package | `triton/` | CPU fallback function is tested. GPU kernel is not executed because Triton and PyTorch are not installed. |
| Mojo experiment | `mojo/` | Source only. Not compiled or tested. |

No accelerator result is a release claim until it is built, run, and recorded with hardware metadata on a machine that has the required device and toolkit. See `docs/performance.md`.
