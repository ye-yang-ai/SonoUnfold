"""Read the frozen benchmark assignment without reassigning any video."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Iterable

FROZEN_ASSIGNMENT = Path("data/annotations/benchmark_v1.4/split_assignments.jsonl")
FROZEN_ASSIGNMENT_SHA256 = "5211c15ff694db457e10f56f1cb848e83804bf9d06504f973fd3598a85a20b91"


def frozen_splits(repo_root: Path, dataset: str, videos: Iterable[dict[str, Any]], *,
                  assignment_path: Path = FROZEN_ASSIGNMENT,
                  expected_digest: str = FROZEN_ASSIGNMENT_SHA256) -> list[dict[str, Any]]:
    path = assignment_path if assignment_path.is_absolute() else repo_root / assignment_path
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != expected_digest:
        raise ValueError("Frozen split assignment digest mismatch")
    index: dict[tuple[str, str], dict[str, Any]] = {}
    groups: dict[tuple[str, str], str] = {}
    for number, line in enumerate(raw.splitlines(), 1):
        if not line.strip():
            continue
        row = json.loads(line)
        ds, video, group, split = (row.get(key) for key in ("dataset_id", "video_id", "group_id", "data_split"))
        if any(not isinstance(value, str) or not value for value in (ds, video, group)) or split not in {"train", "test"}:
            raise ValueError(f"Invalid frozen split assignment at line {number}")
        key = (ds, video)
        if key in index:
            raise ValueError(f"Duplicate frozen video assignment: {key}")
        group_key = (ds, group)
        if group_key in groups and groups[group_key] != split:
            raise ValueError(f"Frozen group crosses splits: {group_key}")
        groups[group_key] = split
        index[key] = row
    result = []
    seen: set[str] = set()
    for video in videos:
        video_id = str(video["video_id"])
        if video_id in seen:
            raise ValueError(f"Duplicate video in source manifest: {dataset}/{video_id}")
        seen.add(video_id)
        row = index.get((dataset, video_id))
        if row is None:
            raise ValueError(f"Video missing from frozen assignment: {dataset}/{video_id}")
        result.append({"video_id": video_id, "split": row["data_split"], "group_id": row["group_id"],
                       "assignment_method": "frozen_assignment", "assignment_reason": row.get("assignment_reason")})
    return sorted(result, key=lambda row: row["video_id"])
