from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from skerry6.evidence.hashing import sha256_file
from skerry6.models.manifests import ModelManifest, validate_manifest_payload
from skerry6.utils.errors import ModelError
from skerry6.utils.paths import ensure_local_file


class ModelRegistry:
    def __init__(self, cache_dir: str | Path | None = None) -> None:
        self.cache_dir = Path(cache_dir) if cache_dir is not None else self.default_cache_dir()
        self.index_path = self.cache_dir / "registry.json"

    @staticmethod
    def default_cache_dir() -> Path:
        return Path.home() / ".cache" / "skerry6" / "models"

    def _load_index(self) -> dict[str, Any]:
        if not self.index_path.exists():
            return {"schema_version": "1.0.0", "models": {}}
        try:
            payload = json.loads(self.index_path.read_text(encoding="utf-8"))
        except Exception as exc:
            raise ModelError("registry index is not readable", stage="registry") from exc
        if not isinstance(payload, dict) or "models" not in payload:
            raise ModelError("registry index format is invalid", stage="registry")
        return payload

    def _save_index(self, payload: dict[str, Any]) -> None:
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        temp = self.index_path.with_suffix(".tmp")
        temp.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
        temp.replace(self.index_path)

    def register(self, manifest: ModelManifest) -> None:
        index = self._load_index()
        index["models"][manifest.model_id] = manifest.model_dump()
        self._save_index(index)

    def list_models(self) -> list[dict[str, Any]]:
        index = self._load_index()
        entries = []
        for model_id in sorted(index["models"]):
            raw = index["models"][model_id]
            entries.append(
                {
                    "model_id": model_id,
                    "model_version": raw.get("model_version"),
                    "architecture_family": raw.get("architecture_family"),
                    "weight_license": raw.get("weight_license"),
                    "commercial_status": raw.get("commercial_status"),
                    "calibration_status": raw.get("calibration_status"),
                    "weight_present": self.weight_path(model_id).exists(),
                }
            )
        return entries

    def get(self, model_id: str) -> ModelManifest:
        index = self._load_index()
        raw = index["models"].get(model_id)
        if raw is None:
            raise ModelError("model is not registered", stage="registry", details={"model_id": model_id})
        return ModelManifest.model_validate(raw)

    def weight_path(self, model_id: str) -> Path:
        return self.cache_dir / f"{model_id}.weights"

    def verify(self, manifest_path: str | Path) -> dict[str, Any]:
        target = ensure_local_file(manifest_path)
        try:
            payload = json.loads(target.read_text(encoding="utf-8"))
        except Exception as exc:
            raise ModelError("model manifest is not valid JSON", stage="registry") from exc
        manifest = ModelManifest.model_validate(payload)
        report = validate_manifest_payload(payload)
        weight_file = self.weight_path(manifest.model_id)
        if not weight_file.exists():
            raise ModelError("model weight file is not present in cache", stage="registry", details={"model_id": manifest.model_id})
        actual = sha256_file(weight_file)
        expected = manifest.weight_sha256
        report["weight_digest_expected"] = expected
        report["weight_digest_actual"] = actual
        report["digest_match"] = bool(expected is not None and actual == expected)
        if not report["digest_match"]:
            raise ModelError("weight digest mismatch", stage="registry", details={"expected": expected, "actual": actual})
        return report
