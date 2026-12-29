# Inference Benchmarks

The deterministic benchmark runner lives at `scripts/runbenchmarks.py`. It measures the full inspection path of the reference baseline and writes a JSON report with hardware and runtime metadata. No neural inference benchmark exists yet because no neural weights are installed.

Run with:

```bash
python scripts/runbenchmarks.py . 30 3
```
