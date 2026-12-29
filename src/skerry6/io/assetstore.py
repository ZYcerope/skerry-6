from __future__ import annotations

import shutil
from dataclasses import dataclass
from pathlib import Path

from skerry6.evidence.hashing import sha256_file
from skerry6.utils.errors import InputValidationError


@dataclass(frozen=True)
class StoredAsset:
    asset_id: str
    original_path: Path
    stored_path: Path
    immutable: bool = True


class LocalAssetStore:
    def __init__(self, root: str | Path) -> None:
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.assets_dir = self.root / "assets"
        self.assets_dir.mkdir(parents=True, exist_ok=True)

    def ingest(self, source: str | Path) -> StoredAsset:
        original = Path(source)
        if not original.is_file():
            raise InputValidationError("asset source is not a file", stage="assetstore", details={"name": original.name})
        asset_id = sha256_file(original)
        destination = self.assets_dir / asset_id
        if not destination.exists():
            temporary = destination.with_suffix(".partial")
            shutil.copyfile(original, temporary)
            temporary.replace(destination)
            destination.chmod(0o444)
        return StoredAsset(asset_id=asset_id, original_path=original, stored_path=destination)

    def exists(self, asset_id: str) -> bool:
        return (self.assets_dir / asset_id).exists()
