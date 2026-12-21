"""Validate the canonical COVIDx-US frame migration."""

from __future__ import annotations

import argparse
import json
import random
import re
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from PIL import Image, UnidentifiedImageError

from common import DATASET_ID, DEFAULT_REPO_ROOT, MigrationError, atomic_write_json, read_json, read_jsonl, sha256_file

PNG_NAME = re.compile(r"^\d{6}\.png$")
FORBIDDEN_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv", ".dcm", ".h5", ".hdf5", ".zip", ".7z"}


def validate(repo_root: Path) -> dict[str, Any]:
    repo_root = repo_root.resolve()
    manifest_root = repo_root / "data/manifests/frames_v1" / DATASET_ID
    raw_root = repo_root / "data/raw" / DATASET_ID
    videos = read_jsonl(manifest_root / "videos.jsonl")
    frames = read_jsonl(manifest_root / "frame_index.jsonl")
    errors: list[dict[str, Any]] = []
    video_ids = [str(row.get("video_id")) for row in videos]
    if len(set(video_ids)) != len(video_ids):
        errors.append({"code": "duplicate_video_id"})
    videos_by_id = {str(row["video_id"]): row for row in videos}
    frames_root = raw_root / "frames"
    actual_frame_dirs = {path.name for path in frames_root.iterdir() if path.is_dir()} if frames_root.is_dir() else set()
    expected_frame_dirs = set(videos_by_id)
    for video_id in sorted(actual_frame_dirs - expected_frame_dirs):
        errors.append({"code": "orphan_frame_dir", "video_id": video_id})
    for video_id in sorted(expected_frame_dirs - actual_frame_dirs):
        errors.append({"code": "missing_frame_dir", "video_id": video_id})
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    keys: set[tuple[str, int]] = set()
    for row in frames:
        key = (str(row["video_id"]), int(row["frame_index"]))
        if key in keys:
            errors.append({"code": "duplicate_frame_key", "key": list(key)})
        keys.add(key)
        groups[key[0]].append(row)
        path = repo_root / str(row["path"])
        if not path.is_file():
            errors.append({"code": "missing_frame_path", "path": row["path"]})
        elif not PNG_NAME.fullmatch(path.name):
            errors.append({"code": "invalid_frame_name", "path": row["path"]})
    decoded = 0
    for video_id, video in videos_by_id.items():
        rows = sorted(groups.get(video_id, []), key=lambda row: int(row["frame_index"]))
        expected = int(video["num_frames"])
        if [int(row["frame_index"]) for row in rows] != list(range(expected)):
            errors.append({"code": "frame_index_mismatch", "video_id": video_id, "actual": len(rows), "expected": expected})
            continue
        frame_dir = repo_root / str(video["frame_dir"])
        disk = sorted(frame_dir.glob("*.png")) if frame_dir.is_dir() else []
        if [path.name for path in disk] != [f"{index:06d}.png" for index in range(expected)]:
            errors.append({"code": "frame_dir_mismatch", "video_id": video_id})
            continue
        source = repo_root / str(video["source_path"])
        if not source.is_file() or sha256_file(source) != str(video["source_sha256"]):
            errors.append({"code": "source_missing_or_hash_mismatch", "video_id": video_id})
        positions = {0, expected - 1}
        if expected > 2:
            positions.add(random.Random(video_id).randrange(1, expected - 1))
        for position in positions:
            path = repo_root / str(rows[position]["path"])
            try:
                with Image.open(path) as image:
                    image.load()
                    if image.format != "PNG" or image.size != (int(video["width"]), int(video["height"])):
                        errors.append({"code": "sample_format_or_size_mismatch", "path": rows[position]["path"]})
            except (OSError, UnidentifiedImageError) as exc:
                errors.append({"code": "sample_decode_failed", "path": rows[position]["path"], "message": str(exc)})
            decoded += 1
    if raw_root.exists():
        for path in raw_root.rglob("*"):
            if path.is_file() and path.suffix.casefold() in FORBIDDEN_EXTENSIONS:
                errors.append({"code": "forbidden_raw_media", "path": path.relative_to(repo_root).as_posix()})
    report = {"schema_version": 1, "dataset": DATASET_ID, "status": "passed" if not errors else "failed", "validated_at": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"), "videos": len(videos), "frames": len(frames), "decoded_acceptance_sample_frames": decoded, "errors": errors}
    atomic_write_json(manifest_root / "runs/validation.json", report)
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", type=Path, default=DEFAULT_REPO_ROOT)
    args = parser.parse_args()
    try:
        report = validate(args.repo_root)
    except (MigrationError, OSError, KeyError, ValueError) as exc:
        print(f"COVIDx-US validation failed: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if report["status"] == "passed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
