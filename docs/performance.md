# Performance

## Objective

The requested target is p95 latency at or below 200 ms for a specified single-frame neural inference path on a named device and fixed resolution. It is not a universal guarantee. As of 0.2.20 the target is **unverified**.

## Benchmark classes

| Class | Status in 0.2.20 |
|---|---|
| Model only | Not available; no neural weights |
| Inference path | Not available; no neural weights |
| Full inspection path | Measured for the deterministic reference baseline |
| High resolution tiled path | Supported by pipeline; not separately profiled |

## Measured result: reference baseline on container CPU

Environment: gVisor container, Linux 4.19.0, x86_64, 2 logical CPUs, CPU model not exposed, no accelerator, Python 3.12.3, NumPy 2.6.0, Pillow 13.0.0, Pydantic 2.14.4, Rust 1.101.0 with `skerry6native` active.

Workload: one 640x480 RGB PNG with a synthetic dark vertical line, `surface_segmentation` task, `reference` backend, single tile, batch size 1, 3 warm-up iterations, 30 timed iterations. Boundary: decode, validation, quality, preprocessing, baseline inference, postprocessing, geospatial decision, bundle validation, hash computation. Evidence file writing is excluded.

| Metric | Value |
|---|---|
| p50 | 100.5733 ms |
| p90 | 114.4783 ms |
| p95 | 121.5361 ms |
| p99 | 127.3825 ms |
| min | 88.9371 ms |
| max | 127.3825 ms |
| mean | 101.6331 ms |
| throughput | 9.8393 images/s |

Stage means: decode and validate 14.35 ms, quality 6.35 ms, preprocessing 25.66 ms, inference 0.14 ms, postprocessing 50.80 ms, geospatial 0.02 ms. Postprocessing includes connected-component analysis implemented in pure Python; it is the next candidate for Rust acceleration.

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
