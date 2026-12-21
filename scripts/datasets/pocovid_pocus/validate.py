"""Validate the published POCOVID POCUS data without reading local source media."""

from __future__ import annotations

import argparse
import json
import random
import re
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from PIL import Image, UnidentifiedImageError

from common import (
    DATASET_ID,
    DEFAULT_REPO_ROOT,
    PipelineError,
    atomic_write_json,
    read_jsonl,
    verify_public_sources,
)


PNG_NAME = re.compile(r"^\d{6}\.png$")
FORBIDDEN_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv", ".dcm", ".h5", ".hdf5", ".zip"}
MIN_SEQUENCE_FRAMES = 2


def validate(repo_root: Path, write_report: bool = True) -> dict[str, Any]:
    repo_root = repo_root.resolve()
    errors: list[dict[str, Any]] = []
    source_hashes = verify_public_sources(repo_root)
    manifest_root = repo_root / "data" / "manifests" / "frames_v1" / DATASET_ID
    annotation_root = repo_root / "data" / "annotations" / "benchmark_v1.4" / DATASET_ID
    raw_root = repo_root / "data" / "raw" / DATASET_ID
    videos = read_jsonl(manifest_root / "videos.jsonl")
    frames = read_jsonl(manifest_root / "frame_index.jsonl")
    masks = read_jsonl(annotation_root / "mask_annotations.jsonl")
    evidence = read_jsonl(annotation_root / "evidence.jsonl")
    videos_by_id = {str(row["video_id"]): row for row in videos}
    if len(videos_by_id) != len(videos):
        errors.append({"code": "duplicate_video_id"})
    frame_groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    frame_keys: set[tuple[str, int]] = set()
    for row in frames:
        key = (str(row["video_id"]), int(row["frame_index"]))
        if key in frame_keys:
            errors.append({"code": "duplicate_frame_key", "key": list(key)})
        frame_keys.add(key)
        frame_groups[key[0]].append(row)
        path = repo_root / str(row["path"])
        if not path.is_file():
            errors.append({"code": "missing_frame_path", "path": row["path"]})
        if not PNG_NAME.fullmatch(path.name):
            errors.append({"code": "invalid_frame_name", "path": row["path"]})
    decoded_samples = 0
    for video_id, video in videos_by_id.items():
        rows = sorted(frame_groups.get(video_id, []), key=lambda row: int(row["frame_index"]))
        expected = int(video["num_frames"])
        if expected < MIN_SEQUENCE_FRAMES:
            errors.append(
                {
                    "code": "insufficient_sequence_length",
                    "video_id": video_id,
                    "actual": expected,
                    "minimum": MIN_SEQUENCE_FRAMES,
                }
            )
            continue
        if len(rows) != expected or [int(row["frame_index"]) for row in rows] != list(range(expected)):
            errors.append(
                {"code": "noncontiguous_or_wrong_frame_count", "video_id": video_id, "actual": len(rows), "expected": expected}
            )
            continue
        frame_dir = repo_root / str(video["frame_dir"])
        if not frame_dir.is_dir():
            errors.append({"code": "missing_frame_dir", "video_id": video_id})
            continue
        positions = {0, expected - 1}
        if expected > 2:
            seed = int.from_bytes(video_id.encode("utf-8"), "little") % (2**32)
            positions.add(random.Random(seed).randrange(1, expected - 1))
        for position in positions:
            path = repo_root / str(rows[position]["path"])
            try:
                with Image.open(path) as image:
                    image.load()
                    if image.format != "PNG" or image.size != (int(video["width"]), int(video["height"])):
                        errors.append({"code": "sample_frame_format_or_size", "path": rows[position]["path"]})
            except (OSError, UnidentifiedImageError) as exc:
                errors.append({"code": "sample_frame_decode_failed", "path": rows[position]["path"], "message": str(exc)})
            decoded_samples += 1
    for path in raw_root.rglob("*"):
        if path.is_file() and path.suffix.casefold() in FORBIDDEN_EXTENSIONS:
            errors.append({"code": "forbidden_raw_media", "path": path.relative_to(repo_root).as_posix()})
    mask_keys: set[tuple[str, int]] = set()
    nonempty_masks = 0
    for row in masks:
        key = (str(row["video_id"]), int(row["frame_index"]))
        if key in mask_keys:
            errors.append({"code": "duplicate_mask_key", "key": list(key)})
        mask_keys.add(key)
        if key not in frame_keys:
            errors.append({"code": "mask_frame_missing", "key": list(key)})
            continue
        mask_path = repo_root / str(row["mask_path"])
        frame_path = repo_root / next(item["path"] for item in frame_groups[key[0]] if int(item["frame_index"]) == key[1])
        try:
            with Image.open(mask_path) as mask, Image.open(frame_path) as frame:
                mask.load()
                if mask.format != "PNG" or mask.size != frame.size:
                    errors.append({"code": "mask_frame_size_mismatch", "mask_path": row["mask_path"]})
                histogram = mask.convert("L").histogram()
                intermediate = [value for value in range(1, 255) if histogram[value]]
                if intermediate:
                    errors.append({"code": "nonbinary_mask", "mask_path": row["mask_path"], "values": intermediate[:20]})
                if histogram[255]:
                    nonempty_masks += 1
        except (OSError, UnidentifiedImageError) as exc:
            errors.append({"code": "mask_decode_failed", "mask_path": row["mask_path"], "message": str(exc)})
    evidence_ids: set[str] = set()
    evidence_types: Counter[str] = Counter()
    for row in evidence:
        evidence_id = str(row["evidence_id"])
        if evidence_id in evidence_ids:
            errors.append({"code": "duplicate_evidence_id", "evidence_id": evidence_id})
        evidence_ids.add(evidence_id)
        evidence_types[str(row["evidence_type"])] += 1
        if str(row["video_id"]) not in videos_by_id:
            errors.append({"code": "evidence_video_missing", "evidence_id": evidence_id})
        source_file = str(row.get("source", {}).get("file", ""))
        if not source_file.startswith("data/sources/pocovid_pocus/") or not (repo_root / source_file).is_file():
            errors.append({"code": "evidence_nonpublic_source", "evidence_id": evidence_id, "source_file": source_file})
        if row.get("frame_start") is not None:
            start = int(row["frame_start"])
            end = int(row["frame_end"])
            if start > end or any((str(row["video_id"]), index) not in frame_keys for index in range(start, end + 1)):
                errors.append({"code": "evidence_frame_range_invalid", "evidence_id": evidence_id})
        mask_path = row.get("annotation", {}).get("mask_path")
        if mask_path and not (repo_root / str(mask_path)).is_file():
            errors.append({"code": "evidence_mask_missing", "evidence_id": evidence_id})
    report = {
        "schema_version": 1,
        "dataset": DATASET_ID,
        "status": "passed" if not errors else "failed",
        "validated_at": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        "samples": len(videos),
        "frames": len(frames),
        "masks": len(masks),
        "nonempty_masks": nonempty_masks,
        "evidence": len(evidence),
        "evidence_by_type": dict(sorted(evidence_types.items())),
        "decoded_acceptance_sample_frames": decoded_samples,
        "public_source_sha256": source_hashes,
        "errors": errors,
    }
    if write_report:
        run_root = manifest_root / "runs"
        atomic_write_json(run_root / "validation.json", report)
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", type=Path, default=DEFAULT_REPO_ROOT)
    args = parser.parse_args()
    try:
        report = validate(args.repo_root)
    except PipelineError as exc:
        print(f"POCOVID POCUS validation failed: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if report["status"] == "passed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
