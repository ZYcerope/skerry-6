from __future__ import annotations

import subprocess
import sys
import types

from skerry6.runtime.accelerators import accelerator_summary, probe_accelerators


def test_accelerator_report_shape_and_cpu_fallback(monkeypatch):
    for name in ("tensorrt", "triton", "cuvs", "mojo", "onnxruntime"):
        monkeypatch.setitem(sys.modules, name, None)
    report = probe_accelerators()
    assert report["cpu"]["available"] is True
    for name in ("cuda", "tensorrt", "triton", "cuvs", "mojo", "onnxruntime"):
        assert set(report[name]) >= {"role", "available", "version", "reason"}
    assert report["tensorrt"]["available"] is False
    assert report["tensorrt"]["reason"]
    summary = accelerator_summary()
    assert summary["cpu"] is True
    assert all(isinstance(value, bool) for value in summary.values())


def test_accelerator_detects_present_package(monkeypatch):
    fake = types.SimpleNamespace(__version__="11.5.1")
    monkeypatch.setitem(sys.modules, "tensorrt", fake)
    monkeypatch.setitem(sys.modules, "triton", None)
    report = probe_accelerators()
    assert report["tensorrt"]["available"] is True
    assert report["tensorrt"]["version"] == "11.5.1"
    assert report["tensorrt"]["reason"] is None
    assert report["triton"]["available"] is False


def test_core_import_does_not_load_optional_accelerators():
    code = (
        "import sys, skerry6; "
        "loaded = [name for name in ('torch','tensorrt','triton','cuvs','mojo','onnxruntime') if name in sys.modules]; "
        "print(','.join(loaded))"
    )
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert result.stdout.strip() == ""
