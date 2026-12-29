from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

GPU_TRITON_PATH = Path(__file__).resolve().parents[2] / "gpu" / "triton"


def test_triton_cpu_reference_matches_numpy_and_fallback(monkeypatch):
    monkeypatch.syspath_prepend(str(GPU_TRITON_PATH))
    from skerry6kernels.preprocess import has_triton, normalize_chw_cpu, normalize_chw_triton

    rgb = np.array([[[255, 0, 0], [0, 255, 0]], [[0, 0, 255], [255, 255, 255]]], dtype=np.uint8)
    mean = (0.5, 0.5, 0.5)
    std = (0.5, 0.5, 0.5)
    result = normalize_chw_cpu(rgb, mean, std)
    assert result.shape == (3, 2, 2)
    assert result.dtype == np.float32
    assert result[0, 0, 0] == pytest.approx(1.0)
    assert result[1, 0, 1] == pytest.approx(1.0)
    assert result[2, 1, 0] == pytest.approx(1.0)
    assert result[0, 0, 1] == pytest.approx(-1.0)
    assert has_triton() is False
    fallback = normalize_chw_triton(rgb, mean, std)
    np.testing.assert_allclose(fallback, result)
    with pytest.raises(ValueError):
        normalize_chw_cpu(np.zeros((2, 2), dtype=np.uint8), mean, std)
    with pytest.raises(ValueError):
        normalize_chw_cpu(np.zeros((2, 2, 3), dtype=np.float32), mean, std)
    with pytest.raises(ValueError):
        normalize_chw_cpu(rgb, mean, (0.0, 1.0, 1.0))
