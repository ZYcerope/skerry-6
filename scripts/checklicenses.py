from __future__ import annotations

import json
import sys
from pathlib import Path

from skerry6.datasets.manifests import validate_dataset_card
from skerry6.models.manifests import validate_manifest_payload
from skerry6.utils.errors import SkerryError


def audit(root: Path) -> dict[str, object]:
    model_reports = []
    dataset_reports = []
    for path in sorted((root / "research" / "modelmanifests").glob("*.json")):
        payload = json.loads(path.read_text(encoding="utf-8"))
        report = validate_manifest_payload(payload)
        report["source"] = path.name
        model_reports.append(report)
    for path in sorted((root / "research" / "datasetcards").glob("*.json")):
        payload = json.loads(path.read_text(encoding="utf-8"))
        report = validate_dataset_card(payload)
        report["source"] = path.name
        dataset_reports.append(report)
    return {"models": model_reports, "datasets": dataset_reports}


def main() -> int:
    root = Path(sys.argv[1]) if len(sys.argv) > 1 else Path.cwd()
    try:
        report = audit(root)
    except SkerryError as exc:
        sys.stderr.write(json.dumps(exc.to_dict(), sort_keys=True) + "\n")
        return exc.exit_code
    print(json.dumps(report, indent=2, sort_keys=True))
    blocking: list[str] = []
    for item in report["models"]:
        if item.get("commercial_status") == "prohibited" or str(item.get("weight_license")) in ("", "unknown"):
            blocking.append(str(item.get("source")))
    for item in report["datasets"]:
        status = item.get("commercial_use")
        issues = item.get("issues", [])
        if status == "approved" and ("noncommercial_license_detected" in issues or "license_not_on_allowlist" in issues):
            blocking.append(str(item.get("source")))
    if blocking:
        sys.stderr.write("blocking license issues: " + ", ".join(blocking) + "\n")
        return 6
    return 0


if __name__ == "__main__":
    sys.exit(main())
