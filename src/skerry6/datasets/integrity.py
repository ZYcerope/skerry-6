from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from skerry6.evidence.hashing import sha256_file


def exact_duplicate_groups(paths: list[str | Path]) -> list[list[str]]:
    by_digest: dict[str, list[str]] = {}
    for path in paths:
        target = Path(path)
        digest = sha256_file(target)
        by_digest.setdefault(digest, []).append(target.name)
    return [sorted(names) for names in by_digest.values() if len(names) > 1]


def average_hash(path: str | Path, size: int = 8) -> int:
    with Image.open(path) as image:
        small = image.convert("L").resize((size, size))
        pixels = np.asarray(small, dtype=np.float32)
    mean = float(pixels.mean())
    bits = (pixels > mean).reshape(-1)
    value = 0
    for bit in bits:
        value = (value << 1) | int(bool(bit))
    return value


def hamming_distance(a: int, b: int) -> int:
    return int(bin(a ^ b).count("1"))


def near_duplicate_pairs(paths: list[str | Path], max_distance: int = 4) -> list[dict[str, Any]]:
    hashes = [(Path(path).name, average_hash(path)) for path in paths]
    pairs: list[dict[str, Any]] = []
    for i in range(len(hashes)):
        for j in range(i + 1, len(hashes)):
            distance = hamming_distance(hashes[i][1], hashes[j][1])
            if distance <= max_distance:
                pairs.append({"a": hashes[i][0], "b": hashes[j][0], "hamming_distance": distance})
    return pairs


def summarize_integrity(paths: list[str | Path]) -> dict[str, Any]:
    exact = exact_duplicate_groups(paths)
    near = near_duplicate_pairs(paths) if 0 < len(paths) <= 500 else []
    return {
        "image_count": len(paths),
        "exact_duplicate_groups": exact,
        "near_duplicate_pairs": near,
        "clean": not exact and not near,
    }
