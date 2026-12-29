from __future__ import annotations

from collections import defaultdict
from typing import Any

from skerry6.utils.errors import DatasetError

SPLITS = ("train", "validation", "test")


def validate_grouped_split(records: list[dict[str, Any]]) -> dict[str, Any]:
    if not records:
        raise DatasetError("split manifest is empty", stage="splits")
    group_to_splits: dict[str, set[str]] = defaultdict(set)
    counts = {split: 0 for split in SPLITS}
    seen_ids: set[str] = set()
    for record in records:
        if "id" not in record or "split" not in record or "group" not in record:
            raise DatasetError("split record requires id, split and group", stage="splits")
        record_id = str(record["id"])
        split = str(record["split"])
        group = str(record["group"])
        if record_id in seen_ids:
            raise DatasetError("duplicate record id in split manifest", stage="splits", details={"id": record_id})
        seen_ids.add(record_id)
        if split not in SPLITS:
            raise DatasetError("unknown split name", stage="splits", details={"split": split})
        if not group:
            raise DatasetError("group key must not be empty", stage="splits", details={"id": record_id})
        group_to_splits[group].add(split)
        counts[split] += 1
    leakage = sorted(group for group, splits in group_to_splits.items() if len(splits) > 1)
    missing = [split for split in SPLITS if counts[split] == 0]
    return {
        "valid": not leakage,
        "group_count": len(group_to_splits),
        "counts": counts,
        "leaking_groups": leakage,
        "empty_splits": missing,
    }


def assert_no_leakage(records: list[dict[str, Any]]) -> None:
    report = validate_grouped_split(records)
    if not report["valid"]:
        raise DatasetError("grouped split leaks groups across splits", stage="splits", details={"leaking_groups": report["leaking_groups"][:20]})
