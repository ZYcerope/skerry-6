# Source Layout

`src/` contains the installable `skerry6` Python package. The package directory name must match the import name `skerry6`.

| Entry | Purpose |
|---|---|
| `skerry6/` | Python package: CLI, pipeline, vision, tracking, geometry, evidence, geospatial, runtime |
| `skerry6/py.typed` | Typed package marker |
| `skerry6/pipeline/runner.py` | Image and video orchestration with tracker wiring |
| `skerry6/tracking/tracker.py` | Sequence-local multi-object tracker using the box index |
| `skerry6/geometry/spatialindex.py` | Brute-force, Python grid, and C++-backed grid box indexes |
| `skerry6/runtime/cppbridge.py` | ctypes bridge to `native/cpp` shared library |

The compiled `_nativecpp.so` is a build artifact created by `python scripts/buildcpp.py` and is ignored by Git.
