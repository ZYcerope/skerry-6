# CUDA C++ track

Source-only kernel primitives for optional NVIDIA acceleration. Expected toolchain: CUDA Toolkit 13.5.1 with a C++23-capable host compiler.

Files:

- `include/skerry6/tensorview.cuh`: checked tensor view descriptor.
- `include/skerry6/buffers.cuh`: device buffer lease contract.
- `include/skerry6/kernels.cuh`: C entry declarations.
- `src/preprocess.cu`: RGB uint8 HWC to normalized float32 CHW kernel.

Status: not compiled and not tested in 0.2.24. No build was attempted because the build environment has no CUDA toolkit or NVIDIA device. The kernel launch is not wired into the Python runtime.
