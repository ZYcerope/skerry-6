# Performance

## Objective

The requested target is p95 latency at or below 200 ms for a specified single-frame neural inference path on a named device and fixed resolution. It is not a universal guarantee. As of 0.2.21 the target is **unverified**.

## Benchmark classes

| Class | Status in 0.2.21 |
|---|---|
| Model only | Not available; no neural weights |
| Inference path | Not available; no neural weights |
| Full inspection path | Measured for the deterministic reference baseline |
| High resolution tiled path | Supported by pipeline; not separately profiled |

## Measured result: reference baseline on container CPU

Environment: gVisor container, Linux 4.19.0, x86_64, 2 logical CPUs, CPU model not exposed, no accelerator, Python 3.12.3, NumPy 2.6.0, Pillow 13.0.0, Pydantic 2.14.4, Rust 1.101.0 with `skerry6native` active, g++ 13.3.0 for the C++ box-index engine.

Workload: one 640x480 RGB PNG with a synthetic dark vertical line, `surface_segmentation` task, `reference` backend, single tile, batch size 1, 3 warm-up iterations, 30 timed iterations. Boundary: decode, validation, quality, preprocessing, baseline inference, postprocessing, geospatial decision, bundle validation, hash computation. Evidence file writing is excluded.

| Metric | Value |
|---|---|
| p50 | 97.9828 ms |
| p90 | 131.6475 ms |
| p95 | 141.0001 ms |
| p99 | 147.4157 ms |
| min | 87.4863 ms |
| max | 147.4157 ms |
| mean | 106.7697 ms |
| throughput | 9.366 images/s |

Stage means: decode and validate 15.98 ms, quality 7.27 ms, preprocessing 31.23 ms, inference 0.17 ms, postprocessing 47.28 ms, geospatial 0.02 ms. Postprocessing includes connected-component analysis implemented in pure Python; it is the next candidate for native acceleration. This single-image measurement does not include the tracker, which is used by the video pipeline.

Raw report: `benchmarks/results/cpureferencebenchmark_latest.json` after running the script. The results directory is ignored by Git, so the report is generated locally.

Reproduce:

```bash
python scripts/runbenchmarks.py . 30 3
```

## Why the 200 ms claim is not made

- The reference baseline is not a neural model.
- No RF-DETR weights, PyTorch runtime, GPU, or edge device were available.
- No accuracy regression suite exists for quantized or compiled variants.

## Rules for future claims

- Name device, resolution, model, precision, backend, batch size, warm-up, and sync policy.
- Report p50, p90, p95, p99, min, max, mean, throughput, and memory.
- Separate cold start from warm inference.
- Re-run accuracy checks after any optimization.
