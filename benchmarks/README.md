# Benchmarks

Definitions, hardware manifests, and raw result metadata live here. Raw result files under `benchmarks/results/` are local measurements and are ignored by Git; only committed definitions and summaries belong in the repository.

## Benchmark classes

| Class | Boundary | Command |
|---|---|---|
| Model only | Prepared tensor to raw output | Not available without a neural backend |
| Inference path | Preprocessing, model, decoding | Not available without a neural backend |
| Full inspection | Decode through evidence assembly | `python scripts/runbenchmarks.py . 30 3` |
| Elevated resolution | Tiled high-resolution path | `python scripts/runbenchmarks.py` with larger fixtures |

## Honest status

The only measured result for 0.2.20 is the deterministic reference surface baseline on a container CPU. It is not a neural network. The 200 ms p95 neural inference objective remains unverified because no GPU, RF-DETR weights, or target edge device was available in the build environment.

See `docs/performance.md` and `benchmarks/results/cpureferencebenchmark_latest.json` after running the script.
