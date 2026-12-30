# Security Policy

## Supported versions

| Version | Supported |
|---|---|
| 0.2.25 | yes |
| earlier snapshots | no |

## Scope

Skerry-6 treats images, videos, metadata, model manifests, and dataset cards as untrusted input.

Controls implemented in 0.2.25:

- Maximum file size, width, height, pixel count, and decoded byte limits.
- Content signature checks before decode.
- No execution of metadata payloads, macros, or model code from input files.
- Explicit atomic evidence writes.
- No automatic network download of models or data.
- No telemetry.
- Structured logs that do not record image contents or full tensor data.

## Reporting

Report a vulnerability through a private channel to the maintainer. Include the affected version, a minimal synthetic reproduction, and the impact. Do not attach private site imagery or credentials.

## Dependency advisory exception

Pillow 13.0.0 is matched by GHSA-rr9w-vmjp-9cg9. No fixed release is published at this snapshot. The security workflow ignores only this advisory ID and continues to fail on any other finding.

## Not covered

- No claim of complete anonymization in derived outputs.
- No audit of optional third-party backends such as PyTorch, TensorRT, or GDAL.
- No network service is provided by this repository.
