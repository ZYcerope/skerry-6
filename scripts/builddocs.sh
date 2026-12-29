#!/usr/bin/env bash
set -euo pipefail

python3 - <<'PY'
from pathlib import Path
import sys

root = Path.cwd()
required = [
    "README.md",
    "CHANGELOG.md",
    "docs/architecture.md",
    "docs/productdefinition.md",
    "docs/cameracalibration.md",
    "docs/modelstrategy.md",
    "docs/dataformat.md",
    "docs/datasetgovernance.md",
    "docs/performance.md",
    "docs/geospatial.md",
    "docs/researchmethod.md",
    "docs/roadmap.md",
    "research/papers.md",
    "research/communitynotes.md",
    "research/datasetregister.md",
]
missing = [item for item in required if not (root / item).exists()]
if missing:
    sys.stderr.write("missing documentation files:\n" + "\n".join(missing) + "\n")
    sys.exit(1)
for item in required:
    text = (root / item).read_text(encoding="utf-8")
    if not text.strip():
        sys.stderr.write(f"empty documentation file: {item}\n")
        sys.exit(1)
print("documentation set is complete")
PY
