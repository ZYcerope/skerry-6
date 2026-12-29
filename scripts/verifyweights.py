from __future__ import annotations

import json
import sys
from pathlib import Path

from skerry6.evidence.hashing import sha256_file
from skerry6.models.manifests import ModelManifest
from skerry6.utils.errors import SkerryError


def main() -> int:
    if len(sys.argv) < 2:
        sys.stderr.write("usage: verifyweights.py MODEL_MANIFEST [WEIGHT_FILE]\n")
        return 2
    manifest_path = Path(sys.argv[1])
    try:
        manifest = ModelManifest.model_validate(json.loads(manifest_path.read_text(encoding="utf-8")))
    except Exception as exc:
        sys.stderr.write(f"invalid model manifest: {type(exc).__name__}\n")
        return 6
    if len(sys.argv) < 3:
        print(json.dumps({"model_id": manifest.model_id, "expected": manifest.weight_sha256, "weight_file": None}, indent=2))
        return 0
    weight_path = Path(sys.argv[2])
    if not weight_path.is_file():
        sys.stderr.write("weight file not found\n")
        return 5
    actual = sha256_file(weight_path)
    match = manifest.weight_sha256 is not None and actual == manifest.weight_sha256
    print(json.dumps({"model_id": manifest.model_id, "expected": manifest.weight_sha256, "actual": actual, "match": match}, indent=2))
    return 0 if match else 5


if __name__ == "__main__":
    try:
        sys.exit(main())
    except SkerryError as exc:
        sys.stderr.write(json.dumps(exc.to_dict(), sort_keys=True) + "\n")
        sys.exit(exc.exit_code)
