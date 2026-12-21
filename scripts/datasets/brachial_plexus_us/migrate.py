"""Migrate Brachial Plexus US frames, masks, and structured annotations."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import shutil
import sys
import uuid
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

from PIL import Image, UnidentifiedImageError


DATASET_ID = "brachial_plexus_us"
DEFAULT_REPO_ROOT = Path(__file__).resolve().parents[3]
# Immutable upstream export directory; this is a source name, not the active release.
SOURCE_MANIFEST_DIR = Path("benchmark_v1.2") / "manifests"
SOURCE_FRAME_ROOT = Path("benchmark_v1.2") / "frames"
DEVICES = ("Butterfly", "eSaote", "Sonosite")
MASK_TYPES = ("ac", "needle")
FRAME_RE = re.compile(r"^(?P<stem>.+)_(?P<index>\d+)\.jpg$", re.IGNORECASE)


class MigrationError(RuntimeError):
    """Raised when the source cannot be migrated without ambiguity."""


def _relative(path: Path, repo_root: Path) -> str:
    return path.relative_to(repo_root).as_posix()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _inventory_hash(root: Path) -> str:
    digest = hashlib.sha256()
    for path in sorted(p for p in root.rglob("*") if p.is_file()):
        relative = path.relative_to(root).as_posix()
        digest.update(f"{relative}\0{path.stat().st_size}\n".encode("utf-8"))
    return digest.hexdigest()


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        temporary.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def _atomic_write_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        with temporary.open("w", encoding="utf-8", newline="\n") as handle:
            for row in rows:
                handle.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")))
                handle.write("\n")
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def _verify_image(path: Path, expected_size: tuple[int, int], expected_format: str | None = None) -> tuple[str, str]:
    try:
        with Image.open(path) as image:
            image.load()
            if image.size != expected_size:
                raise MigrationError(
                    f"Unexpected image size: {path} size={image.size} expected={expected_size}"
                )
            image_format = str(image.format or "unknown")
            image_mode = image.mode
            if expected_format and image_format.upper() != expected_format.upper():
                raise MigrationError(
                    f"Unexpected image format: {path} format={image_format} expected={expected_format}"
                )
        return image_format, image_mode
    except (OSError, UnidentifiedImageError) as exc:
        raise MigrationError(f"Unreadable image: {path}") from exc


def _copy_png(source: Path, destination: Path, expected_size: tuple[int, int]) -> tuple[str, str]:
    destination.parent.mkdir(parents=True, exist_ok=True)
    try:
        with Image.open(source) as image:
            if image.format != "JPEG" or image.size != expected_size:
                raise MigrationError(
                    f"Unexpected source mask: {source} format={image.format} size={image.size} expected={expected_size}"
                )
            image.load()
            source_format, source_mode = str(image.format), image.mode
            image.save(destination, format="PNG")
    except (OSError, UnidentifiedImageError) as exc:
        raise MigrationError(f"Could not convert image to PNG: {source}") from exc
    return source_format, source_mode


def _copy_with_hash(source: Path, destination: Path, digest: hashlib._Hash) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    with source.open("rb") as source_handle, destination.open("wb") as destination_handle:
        for chunk in iter(lambda: source_handle.read(1024 * 1024), b""):
            destination_handle.write(chunk)
            digest.update(chunk)
    shutil.copystat(source, destination)


def _complete_file(path: Path) -> bool:
    return path.is_file() and path.stat().st_size > 0


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    try:
        with path.open("r", encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, 1):
                if not line.strip():
                    continue
                try:
                    value = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise MigrationError(f"Invalid JSONL at {path}:{line_number}") from exc
                if not isinstance(value, dict):
                    raise MigrationError(f"JSONL row is not an object at {path}:{line_number}")
                rows.append(value)
    except OSError as exc:
        raise MigrationError(f"Could not read JSONL: {path}") from exc
    return rows


def _load_subject_csv(path: Path) -> dict[str, dict[str, str]]:
    try:
        with path.open("r", encoding="utf-8-sig", newline="") as handle:
            rows = list(csv.DictReader(handle))
    except OSError as exc:
        raise MigrationError(f"Could not read subject metadata: {path}") from exc
    result: dict[str, dict[str, str]] = {}
    for row in rows:
        video_name = str(row.get("vid_name", "")).strip()
        if not video_name or video_name in result:
            raise MigrationError(f"Invalid or duplicate vid_name in {path}: {video_name!r}")
        result[video_name] = {str(key): str(value or "") for key, value in row.items()}
    return result


def _numeric_jpgs(directory: Path, stem: str) -> dict[int, Path]:
    if not directory.is_dir():
        raise MigrationError(f"Missing annotation directory: {directory}")
    result: dict[int, Path] = {}
    for path in directory.iterdir():
        if not path.is_file() or path.suffix.lower() != ".jpg":
            continue
        match = FRAME_RE.fullmatch(path.name)
        if match is None or match.group("stem") != stem:
            raise MigrationError(f"Unexpected mask filename: {path}")
        frame_index = int(match.group("index"))
        if frame_index in result:
            raise MigrationError(f"Duplicate mask frame index: {path}")
        result[frame_index] = path
    return result


def _parse_bbox_file(path: Path, video_id: str, video: dict[str, Any], repo_root: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    if not path.is_file():
        raise MigrationError(f"Missing bbox annotation file: {path}")
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                payload = json.loads(line)
            except json.JSONDecodeError as exc:
                raise MigrationError(f"Invalid bbox JSON at {path}:{line_number}") from exc
            if not isinstance(payload, dict) or len(payload) != 1:
                raise MigrationError(f"Unexpected bbox row at {path}:{line_number}")
            frame_key, annotation = next(iter(payload.items()))
            frame_index = int(frame_key)
            if not 0 <= frame_index < int(video["num_frames"]):
                raise MigrationError(f"BBox frame out of range at {path}:{line_number}: {frame_index}")
            if not isinstance(annotation, dict):
                raise MigrationError(f"Invalid bbox annotation at {path}:{line_number}")
            raw_boxes = annotation.get("bounding_boxes", "[]")
            if isinstance(raw_boxes, str):
                if raw_boxes.strip().casefold() == "none":
                    boxes = []
                else:
                    try:
                        boxes = json.loads(raw_boxes)
                    except json.JSONDecodeError as exc:
                        raise MigrationError(f"Invalid bounding_boxes string at {path}:{line_number}") from exc
            else:
                boxes = raw_boxes
            if not isinstance(boxes, list):
                raise MigrationError(f"Bounding boxes are not a list at {path}:{line_number}")
            normalized_boxes: list[list[int | float]] = []
            for box in boxes:
                if not isinstance(box, list) or len(box) != 4:
                    raise MigrationError(f"Invalid bbox shape at {path}:{line_number}")
                normalized_boxes.append([float(value) if isinstance(value, float) else int(value) for value in box])
            union = None
            if normalized_boxes:
                left = min(float(box[0]) for box in normalized_boxes)
                top = min(float(box[1]) for box in normalized_boxes)
                right = max(float(box[0]) + float(box[2]) for box in normalized_boxes)
                bottom = max(float(box[1]) + float(box[3]) for box in normalized_boxes)
                union = [left, top, right - left, bottom - top]
            width, height = int(video["width"]), int(video["height"])
            clipped = None
            if union is not None:
                left = max(0.0, min(float(width), union[0]))
                top = max(0.0, min(float(height), union[1]))
                right = max(0.0, min(float(width), union[0] + union[2]))
                bottom = max(0.0, min(float(height), union[1] + union[3]))
                if right > left and bottom > top:
                    clipped = [left, top, right - left, bottom - top]
            records.append(
                {
                    "dataset": DATASET_ID,
                    "video_id": video_id,
                    "frame_index": frame_index,
                    "source_frame_index": frame_index,
                    "tracker": annotation.get("tracker"),
                    "boxes_xywh": normalized_boxes,
                    "union_bbox_xywh": union,
                    "union_bbox_clipped_xywh": clipped,
                    "source": {
                        "path": _relative(path, repo_root),
                        "selector": f"line={line_number};frame_key={frame_key}",
                    },
                }
            )
    return records


def _parse_needle_file(path: Path, video_id: str, video: dict[str, Any], repo_root: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        raise MigrationError(f"Missing needle coordinate file: {path}")
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise MigrationError(f"Invalid needle coordinate JSON: {path}") from exc
    if not isinstance(payload, dict):
        raise MigrationError(f"Needle coordinates are not an object: {path}")
    records: list[dict[str, Any]] = []
    for frame_key, value in payload.items():
        frame_index = int(frame_key)
        if not 0 <= frame_index < int(video["num_frames"]):
            raise MigrationError(f"Needle frame out of range: {path}:{frame_key}")
        if not isinstance(value, dict) or not isinstance(value.get("start"), list) or not isinstance(value.get("stop"), list):
            raise MigrationError(f"Invalid needle coordinate record: {path}:{frame_key}")
        if len(value["start"]) != 2 or len(value["stop"]) != 2:
            raise MigrationError(f"Needle coordinate is not a point: {path}:{frame_key}")
        records.append(
            {
                "dataset": DATASET_ID,
                "video_id": video_id,
                "frame_index": frame_index,
                "source_frame_index": frame_index,
                "tip_start_xy": value["start"],
                "tail_stop_xy": value["stop"],
                "source": {
                    "path": _relative(path, repo_root),
                    "selector": f"json_key={frame_key}",
                },
            }
        )
    return sorted(records, key=lambda row: row["frame_index"])


def _build_records(repo_root: Path) -> tuple[
    list[dict[str, Any]],
    list[dict[str, Any]],
    list[dict[str, Any]],
    list[dict[str, Any]],
    list[dict[str, Any]],
    dict[str, Any],
]:
    dataset_root = repo_root / "Ultrasound video dataset" / "Brachial Plexus US"
    source_manifest_dir = dataset_root / SOURCE_MANIFEST_DIR
    source_frame_root = dataset_root / SOURCE_FRAME_ROOT
    videos_manifest_path = source_manifest_dir / "videos.jsonl"
    frame_manifest_path = source_manifest_dir / "frame_index.jsonl"
    if not videos_manifest_path.is_file() or not frame_manifest_path.is_file():
        raise MigrationError("Existing benchmark frame manifests are required for this migration")
    source_videos = _load_jsonl(videos_manifest_path)
    source_frames = _load_jsonl(frame_manifest_path)
    if len(source_videos) != 226:
        raise MigrationError(f"Expected 226 formal videos in source manifest, found {len(source_videos)}")
    if len({row.get("video_id") for row in source_videos}) != len(source_videos):
        raise MigrationError("Duplicate source video_id")
    frame_by_video: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in source_frames:
        frame_by_video[str(row["video_id"])].append(row)
    subject_by_device: dict[str, dict[str, dict[str, str]]] = {}
    for device in DEVICES:
        subject_by_device[device] = _load_subject_csv(dataset_root / "data" / device / "subjects_data.csv")

    videos: list[dict[str, Any]] = []
    frames: list[dict[str, Any]] = []
    bbox_records: list[dict[str, Any]] = []
    needle_records: list[dict[str, Any]] = []
    mask_index: list[dict[str, Any]] = []
    subject_records: list[dict[str, Any]] = []
    video_lookup: dict[str, dict[str, Any]] = {}
    source_video_paths: set[str] = set()

    for source_video in sorted(source_videos, key=lambda row: str(row["video_id"])):
        video_id = str(source_video["video_id"])
        source_path = Path(str(source_video["source_path"]).replace("\\", "/"))
        source_video_path = repo_root / "Ultrasound video dataset" / "Brachial Plexus US" / source_path
        if not source_video_path.is_file():
            raise MigrationError(f"Missing source video: {source_video_path}")
        source_video_paths.add(source_video_path.name)
        device = str(source_video["device"])
        stem = source_video_path.stem
        metadata = subject_by_device[device].get(stem)
        if metadata is None:
            raise MigrationError(f"Missing subject metadata for {device}/{stem}")
        source_frame_rows = sorted(frame_by_video.get(video_id, []), key=lambda row: int(row["frame_index"]))
        if len(source_frame_rows) != int(source_video["num_frames"]):
            raise MigrationError(f"Frame manifest count mismatch for {video_id}")
        expected_indices = list(range(len(source_frame_rows)))
        if [int(row["frame_index"]) for row in source_frame_rows] != expected_indices:
            raise MigrationError(f"Non-contiguous source frame manifest for {video_id}")
        source_dir = source_frame_root / video_id
        source_frame_paths = sorted(source_dir.glob("*.png"))
        if len(source_frame_paths) != len(source_frame_rows):
            raise MigrationError(f"Existing extracted frame count mismatch for {video_id}")
        expected_size = (int(source_video["width"]), int(source_video["height"]))
        sample_indices = {0, len(source_frame_rows) // 2, len(source_frame_rows) - 1}
        for index in sorted(sample_indices):
            _verify_image(source_dir / f"{index:06d}.png", expected_size, "PNG")

        canonical_video = dict(source_video)
        canonical_video.update(
            {
                "frame_dir": f"data/raw/{DATASET_ID}/frames/{video_id}",
                "source_path": _relative(source_video_path, repo_root),
                "source_sha256": _sha256_file(source_video_path),
                "source_hash_basis": "source_mp4_content",
                "source_size_bytes": source_video_path.stat().st_size,
                "source_frame_dir": _relative(source_dir, repo_root),
                "source_metadata_path": _relative(dataset_root / "data" / device / "subjects_data.csv", repo_root),
                "source_metadata_selector": f"vid_name={stem}",
                "nerve": metadata.get("nerve") or None,
                "left_right": metadata.get("left_right") or None,
                "gain": metadata.get("gain") or None,
                "needle": metadata.get("needle") or None,
                "labels_count": int(metadata["labels_count"]) if metadata.get("labels_count", "").isdigit() else None,
                "frames_cnt": int(metadata.get("frames_cnt") or metadata.get("frame_cnt")) if (metadata.get("frames_cnt") or metadata.get("frame_cnt", "")).isdigit() else None,
                "bbox_annotation_path": _relative(dataset_root / "data" / device / "bb_annotations" / f"{stem}.txt", repo_root),
                "extraction_status": "complete",
            }
        )
        ac_source_dir = dataset_root / "data" / device / "ac_masks" / stem
        ac_files = _numeric_jpgs(ac_source_dir, stem)
        expected_ac_indices = list(range(len(source_frame_rows)))
        if sorted(ac_files) != expected_ac_indices:
            raise MigrationError(
                f"Active-contour mask coverage mismatch for {video_id}: "
                f"actual={len(ac_files)} expected={len(source_frame_rows)}"
            )
        ac_dir = f"data/raw/{DATASET_ID}/masks/ac/{video_id}"
        canonical_video.update({"ac_mask_dir": ac_dir, "ac_mask_count": len(ac_files)})
        ac_source_path = dataset_root / "data" / device / "ac_masks" / stem
        mask_index.append(
            {
                "dataset": DATASET_ID,
                "video_id": video_id,
                "mask_type": "ac_mask",
                "mask_dir": ac_dir,
                "source_dir": _relative(ac_source_path, repo_root),
                "num_masks": len(ac_files),
                "frame_indices": {"min": min(ac_files), "max": max(ac_files), "contiguous": True},
                "source_format": "JPEG",
                "canonical_format": "PNG",
                "semantic": "active_contour_nerve_target",
            }
        )

        needle_source_dir = dataset_root / "data" / "Sonosite" / "needle" / "needle_masks" / stem
        has_needle = device == "Sonosite" and metadata.get("needle", "").strip().lower() == "yes"
        needle_files: dict[int, Path] = {}
        if has_needle:
            needle_files = _numeric_jpgs(needle_source_dir, stem)
            if any(index >= len(source_frame_rows) for index in needle_files):
                raise MigrationError(f"Needle mask frame out of range for {video_id}")
            needle_dir = f"data/raw/{DATASET_ID}/masks/needle/{video_id}"
            canonical_video.update({"needle_mask_dir": needle_dir, "needle_mask_count": len(needle_files)})
            mask_index.append(
                {
                    "dataset": DATASET_ID,
                    "video_id": video_id,
                    "mask_type": "needle_mask",
                    "mask_dir": needle_dir,
                    "source_dir": _relative(needle_source_dir, repo_root),
                    "num_masks": len(needle_files),
                    "frame_indices": {
                        "min": min(needle_files),
                        "max": max(needle_files),
                        "contiguous": sorted(needle_files) == list(range(min(needle_files), max(needle_files) + 1)),
                        "missing": sorted(set(range(len(source_frame_rows))) - set(needle_files)),
                    },
                    "source_format": "JPEG",
                    "canonical_format": "PNG",
                    "semantic": "needle_trajectory",
                }
            )
            coordinate_path = dataset_root / "data" / "Sonosite" / "needle" / "needle_coordinates" / f"{stem}.txt"
            needle_records.extend(_parse_needle_file(coordinate_path, video_id, canonical_video, repo_root))
        else:
            canonical_video.update({"needle_mask_dir": None, "needle_mask_count": 0})

        bbox_path = dataset_root / "data" / device / "bb_annotations" / f"{stem}.txt"
        bbox_for_video = _parse_bbox_file(bbox_path, video_id, canonical_video, repo_root)
        bbox_records.extend(bbox_for_video)
        canonical_video["bbox_annotation_count"] = len(bbox_for_video)
        canonical_video["bbox_annotation_status"] = "present" if bbox_for_video else "empty"
        video_lookup[video_id] = canonical_video
        videos.append(canonical_video)
        subject_records.append(
            {
                "dataset": DATASET_ID,
                "video_id": video_id,
                "device": device,
                "source": {
                    "path": _relative(dataset_root / "data" / device / "subjects_data.csv", repo_root),
                    "selector": f"vid_name={stem}",
                },
                "values": metadata,
            }
        )
        for source_frame in source_frame_rows:
            frame_index = int(source_frame["frame_index"])
            canonical_frame_path = f"data/raw/{DATASET_ID}/frames/{video_id}/{frame_index:06d}.png"
            row = {
                "video_id": video_id,
                "frame_index": frame_index,
                "source_frame_index": int(source_frame.get("source_frame_index", frame_index)),
                "timestamp_sec": source_frame.get("timestamp_sec"),
                "path": canonical_frame_path,
                "source_frame_path": _relative(source_dir / f"{frame_index:06d}.png", repo_root),
                "ac_mask_path": f"data/raw/{DATASET_ID}/masks/ac/{video_id}/{frame_index:06d}.png",
                "needle_mask_path": (
                    f"data/raw/{DATASET_ID}/masks/needle/{video_id}/{frame_index:06d}.png"
                    if frame_index in needle_files
                    else None
                ),
            }
            frames.append(row)

    all_video_files = [
        path
        for device in DEVICES
        for path in (dataset_root / "data" / device / "videos").glob("*.mp4")
    ]
    if len(all_video_files) != 226:
        raise MigrationError(f"Expected 226 formal MP4 files, found {len(all_video_files)}")
    if {path.name for path in all_video_files} != source_video_paths:
        raise MigrationError("Formal video files and source manifest do not match")
    demo_path = dataset_root / "data" / "demo" / "P_021_09.mp4"
    excluded = []
    if demo_path.is_file():
        excluded.append(
            {
                "source_path": _relative(demo_path, repo_root),
                "reason": "demo asset; excluded from formal three-device migration",
                "source_sha256": _sha256_file(demo_path),
            }
        )
    source_inventory = _inventory_hash(dataset_root / "data")
    for video in videos:
        video_id = str(video["video_id"])
        video["source_inventory_sha256"] = source_inventory
        video["bbox_source_sha256"] = _sha256_file(dataset_root / Path(str(video["bbox_annotation_path"])).relative_to("Ultrasound video dataset/Brachial Plexus US"))
    context = {
        "dataset_root": _relative(dataset_root, repo_root),
        "source_inventory_sha256": source_inventory,
        "excluded_sources": excluded,
        "source_manifest_sha256": {
            "videos": _sha256_file(videos_manifest_path),
            "frame_index": _sha256_file(frame_manifest_path),
        },
    }
    return videos, frames, bbox_records, needle_records, mask_index + subject_records, context


def _stage(
    repo_root: Path,
    stage_root: Path,
    videos: list[dict[str, Any]],
    frames: list[dict[str, Any]],
    mask_index: list[dict[str, Any]],
) -> dict[str, str]:
    frame_by_video: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in frames:
        frame_by_video[str(row["video_id"])].append(row)
    mask_rows = [row for row in mask_index if row.get("mask_type") in {"ac_mask", "needle_mask"}]
    mask_by_video_type = {(str(row["video_id"]), str(row["mask_type"])): row for row in mask_rows}
    sequence_hashes: dict[str, str] = {}
    total = sum(int(video["num_frames"]) for video in videos)
    copied = 0
    for video in videos:
        video_id = str(video["video_id"])
        digest = hashlib.sha256()
        digest_complete = True
        source_dir = repo_root / Path(str(video["source_frame_dir"]))
        device = str(video["device"])
        stem = Path(str(video["source_path"])).stem
        ac_source_dir = repo_root / "Ultrasound video dataset" / "Brachial Plexus US" / "data" / device / "ac_masks" / stem
        needle_source_dir = repo_root / "Ultrasound video dataset" / "Brachial Plexus US" / "data" / "Sonosite" / "needle" / "needle_masks" / stem
        needle_files = _numeric_jpgs(needle_source_dir, stem) if int(video.get("needle_mask_count", 0)) else {}
        for row in sorted(frame_by_video[video_id], key=lambda item: int(item["frame_index"])):
            index = int(row["frame_index"])
            source_frame = source_dir / f"{index:06d}.png"
            destination_frame = stage_root / "frames" / video_id / f"{index:06d}.png"
            digest.update(f"{index:06d}.png\0".encode("ascii"))
            ac_source = ac_source_dir / f"{stem}_{index:03d}.jpg"
            ac_destination = stage_root / "masks" / "ac" / video_id / f"{index:06d}.png"
            needle_destination = stage_root / "masks" / "needle" / video_id / f"{index:06d}.png"
            needs_needle = index in needle_files
            if _complete_file(destination_frame) and _complete_file(ac_destination) and (
                not needs_needle or _complete_file(needle_destination)
            ):
                digest_complete = False
                copied += 1
                continue
            if not _complete_file(destination_frame):
                _copy_with_hash(source_frame, destination_frame, digest)
            else:
                digest_complete = False
            if not _complete_file(ac_destination):
                _copy_png(ac_source, ac_destination, (int(video["width"]), int(video["height"])))
            else:
                digest_complete = False
            if index in needle_files:
                needle_source = needle_files[index]
                if not _complete_file(needle_destination):
                    _copy_png(needle_source, needle_destination, (int(video["width"]), int(video["height"])))
                else:
                    digest_complete = False
            copied += 1
            if copied % 1000 == 0 or copied == total:
                print(f"staged {copied}/{total} frame-mask pairs", flush=True)
        sample_indices = {0, int(video["num_frames"]) // 2, int(video["num_frames"]) - 1}
        for index in sorted(sample_indices):
            _verify_image(
                stage_root / "frames" / video_id / f"{index:06d}.png",
                (int(video["width"]), int(video["height"])),
                "PNG",
            )
            _verify_image(
                stage_root / "masks" / "ac" / video_id / f"{index:06d}.png",
                (int(video["width"]), int(video["height"])),
                "PNG",
            )
        if needle_files:
            for index in sorted({min(needle_files), max(needle_files)}):
                _verify_image(
                    stage_root / "masks" / "needle" / video_id / f"{index:06d}.png",
                    (int(video["width"]), int(video["height"])),
                    "PNG",
                )
        if digest_complete:
            sequence_hashes[video_id] = digest.hexdigest()

    actual_frames = sorted((stage_root / "frames").rglob("*.png"))
    actual_ac = sorted((stage_root / "masks" / "ac").rglob("*.png"))
    expected_frames = sum(int(video["num_frames"]) for video in videos)
    expected_ac = expected_frames
    expected_needle = sum(int(video.get("needle_mask_count", 0)) for video in videos)
    actual_needle = sorted((stage_root / "masks" / "needle").rglob("*.png")) if (stage_root / "masks" / "needle").exists() else []
    if len(actual_frames) != expected_frames or len(actual_ac) != expected_ac or len(actual_needle) != expected_needle:
        raise MigrationError(
            f"Staged count mismatch: frames={len(actual_frames)}/{expected_frames}, "
            f"ac_masks={len(actual_ac)}/{expected_ac}, needle_masks={len(actual_needle)}/{expected_needle}"
        )
    return sequence_hashes


def migrate(repo_root: Path, dry_run: bool = False, resume_stage: Path | None = None) -> dict[str, Any]:
    repo_root = repo_root.resolve()
    canonical_root = repo_root / "data" / "raw" / DATASET_ID
    if canonical_root.exists() and not dry_run:
        raise MigrationError(f"Canonical destination already exists: {canonical_root}")
    videos, frames, bbox_records, needle_records, annotation_rows, context = _build_records(repo_root)
    mask_index = [row for row in annotation_rows if row.get("mask_type") in {"ac_mask", "needle_mask"}]
    subject_records = [row for row in annotation_rows if "values" in row]
    run_id = resume_stage.name if resume_stage else datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "_" + uuid.uuid4().hex[:8]
    manifest_root = repo_root / "data" / "manifests" / "frames_v1" / DATASET_ID
    annotation_root = repo_root / "data" / "annotations" / "benchmark_v1.4" / DATASET_ID
    run_root = manifest_root / "runs"
    started_at = datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
    if dry_run:
        return {
            "dataset": DATASET_ID,
            "status": "dry_run",
            "run_id": run_id,
            "videos": len(videos),
            "frames": len(frames),
            "ac_masks": sum(row["num_masks"] for row in mask_index if row["mask_type"] == "ac_mask"),
            "needle_masks": sum(row["num_masks"] for row in mask_index if row["mask_type"] == "needle_mask"),
            "bbox_records": len(bbox_records),
            "needle_coordinate_records": len(needle_records),
            "excluded_sources": context["excluded_sources"],
        }

    stage_root = resume_stage.resolve() if resume_stage else repo_root / "data" / "raw" / ".staging" / DATASET_ID / run_id
    if resume_stage and not stage_root.is_dir():
        raise MigrationError(f"Resume staging directory does not exist: {stage_root}")
    try:
        sequence_hashes = _stage(repo_root, stage_root, videos, frames, mask_index)
        for video in videos:
            if video["video_id"] in sequence_hashes:
                video["frame_sequence_sha256"] = sequence_hashes[video["video_id"]]
        stage_root.replace(canonical_root)
        _atomic_write_jsonl(manifest_root / "videos.jsonl", videos)
        _atomic_write_jsonl(manifest_root / "frame_index.jsonl", frames)
        _atomic_write_jsonl(annotation_root / "bbox_annotations.jsonl", bbox_records)
        _atomic_write_jsonl(annotation_root / "needle_annotations.jsonl", needle_records)
        _atomic_write_jsonl(annotation_root / "mask_index.jsonl", mask_index)
        _atomic_write_jsonl(annotation_root / "subject_metadata.jsonl", subject_records)
        inventory = {
            "schema_version": 1,
            "dataset": DATASET_ID,
            "status": "complete",
            "run_id": run_id,
            "created_at": started_at,
            "videos": len(videos),
            "frames": len(frames),
            "ac_masks": sum(row["num_masks"] for row in mask_index if row["mask_type"] == "ac_mask"),
            "needle_masks": sum(row["num_masks"] for row in mask_index if row["mask_type"] == "needle_mask"),
            "bbox_records": len(bbox_records),
            "needle_coordinate_records": len(needle_records),
            "source_inventory_sha256": context["source_inventory_sha256"],
            "source_manifest_sha256": context["source_manifest_sha256"],
            "excluded_sources": context["excluded_sources"],
            "promoted_to": f"data/raw/{DATASET_ID}",
            "source_modified": False,
            "mask_conversion": "JPEG decoded and saved as PNG without geometric transformation",
            "license_note": "Source README states the deidentified videos are shared under a non-commercial data use agreement; review before redistribution.",
        }
        _atomic_write_json(run_root / "inventory.json", inventory)
        _atomic_write_jsonl(
            run_root / "migration_log.jsonl",
            [
                {
                    "run_id": run_id,
                    "dataset": DATASET_ID,
                    "status": "complete",
                    "started_at": started_at,
                    "completed_at": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
                    "stage_root": f"data/raw/.staging/{DATASET_ID}/{run_id}",
                    "promoted_to": f"data/raw/{DATASET_ID}",
                    "videos": len(videos),
                    "frames": len(frames),
                    "ac_masks": inventory["ac_masks"],
                    "needle_masks": inventory["needle_masks"],
                    "bbox_records": len(bbox_records),
                    "needle_coordinate_records": len(needle_records),
                    "source_modified": False,
                    "raw_annotations_modified": False,
                    "excluded_sources": context["excluded_sources"],
                }
            ],
        )
        return inventory
    except Exception as exc:
        _atomic_write_json(
            run_root / f"migration_failed_{run_id}.json",
            {
                "run_id": run_id,
                "dataset": DATASET_ID,
                "status": "failed",
                "started_at": started_at,
                "failed_at": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
                "stage_root": f"data/raw/.staging/{DATASET_ID}/{run_id}",
                "source_modified": False,
                "error": str(exc),
            },
        )
        raise


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", type=Path, default=DEFAULT_REPO_ROOT)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--resume-stage", type=Path)
    args = parser.parse_args()
    try:
        result = migrate(args.repo_root, dry_run=args.dry_run, resume_stage=args.resume_stage)
    except MigrationError as exc:
        print(f"Brachial Plexus US migration failed: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
