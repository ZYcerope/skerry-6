from __future__ import annotations

from pathlib import Path

from skerry6.utils.errors import InputValidationError


def ensure_local_file(path: str | Path) -> Path:
    candidate = Path(path)
    if ".." in candidate.parts:
        raise InputValidationError("path traversal is not allowed", stage="paths", details={"name": candidate.name})
    resolved = candidate.resolve()
    if not resolved.exists():
        raise InputValidationError("file does not exist", stage="paths", details={"name": candidate.name})
    if not resolved.is_file():
        raise InputValidationError("path is not a file", stage="paths", details={"name": candidate.name})
    return resolved


def redact_path(path: str | Path) -> str:
    candidate = Path(path)
    return candidate.name
