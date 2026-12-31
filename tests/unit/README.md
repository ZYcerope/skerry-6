# Unit Tests

Focused tests for single modules and features. Most run on CPU only.

Highlights:
- `test_training.py`: training step, dataset, and optional CUDA mixed-precision smoke test.
- `test_models.py`: U-Net shapes, lazy torch import, and model registry checks.
- `test_cpp_native.py`: C++ and Python box index parity.
- `test_camera_live.py` and `test_live_overlay.py`: live camera and overlay colors.
- `test_fastscan.py`: fast scan path and large-image presets.
