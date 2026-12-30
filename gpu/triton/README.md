# Triton kernel track

`skerry6kernels/preprocess.py` holds a fused RGB uint8 to normalized float32 CHW Triton kernel with a NumPy CPU reference (`normalize_chw_cpu`).

Status in 0.2.23: the CPU reference is tested. The Triton kernel is not executed because Triton 3.9.0 and PyTorch are not installed in the build environment. The package does not run a GPU kernel when Triton is unavailable.
