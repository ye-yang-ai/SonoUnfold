"""Migrate BUSV frame sequences and normalize source bbox annotations."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
import uuid
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

from PIL import Image, UnidentifiedImageError


DATASET_ID = "busv_breastvid"
DEFAULT_REPO_ROOT = Path(__file__).resolve().parents[3]
SOURCE_SPECS = (
    ("train", "imagenet_vid_train_15frames.json"),
    ("val", "imagenet_vid_val.json"),
)
SOURCE_MANIFEST_RELATIVE = Path("data") / "sources" / DATASET_ID
EXCLUDED_VIDEO_IDS = frozenset(
    {
        "busv_breastvid__train__malignant_4dc30d4e51ee2e48",
        "busv_breastvid__train__malignant_5acb28328e37ef57",
        "busv_breastvid__train__malignant_x3d153e5f5b0bcde5",
        "busv_breastvid__train__malignant_x72853b7ced75b4fb",
    }
)


class MigrationError(RuntimeError):
    """Raised when BUSV cannot be migrated without ambiguity."""


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _slug(value: str) -> str:
    import re

    slug = re.sub(r"[^a-z0-9]+", "_", value.casefold()).strip("_")
    return slug or "unnamed"


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        with temporary.open("w", encoding="utf-8", newline="\n") as handle:
            json.dump(payload, handle, ensure_ascii=False, indent=2)
            handle.write("\n")
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def _atomic_write_jsonl(path: Path, records: Iterable[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        with temporary.open("w", encoding="utf-8", newline="\n") as handle:
            for record in records:
                handle.write(json.dumps(record, ensure_ascii=False, separators=(",", ":")))
                handle.write("\n")
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def _load_json(path: Path) -> dict[str, Any]:
    try:
        with path.open("r", encoding="utf-8") as handle:
            payload = json.load(handle)
    except (OSError, json.JSONDecodeError) as exc:
        raise MigrationError(f"Could not read source JSON: {path}") from exc
    if not isinstance(payload, dict):
        raise MigrationError(f"Source JSON is not an object: {path}")
    return payload


def _normalize_bbox(
    bbox: list[int | float], image_size: tuple[int, int]
) -> list[int] | None:
    x, y, width, height = (float(value) for value in bbox)
    left, right = sorted((x, x + width))
    top, bottom = sorted((y, y + height))
    image_width, image_height = image_size
    left = max(0.0, min(float(image_width), left))
    right = max(0.0, min(float(image_width), right))
    top = max(0.0, min(float(image_height), top))
    bottom = max(0.0, min(float(image_height), bottom))
    if right <= left or bottom <= top:
        return None
    return [
        int(round(left)),
        int(round(top)),
        int(round(right - left)),
        int(round(bottom - top)),
    ]


def _copy_with_hash(source: Path, destination: Path, digest: hashlib._Hash) -> int:
    destination.parent.mkdir(parents=True, exist_ok=True)
    byte_count = 0
    with source.open("rb") as source_handle, destination.open("wb") as destination_handle:
        for chunk in iter(lambda: source_handle.read(1024 * 1024), b""):
            destination_handle.write(chunk)
            digest.update(chunk)
            byte_count += len(chunk)
    shutil.copystat(source, destination)
    return byte_count


def _verify_image(path: Path, expected_size: tuple[int, int]) -> None:
    try:
        with Image.open(path) as opened:
            if opened.format != "PNG" or opened.size != expected_size:
                raise MigrationError(
                    f"Staged image disagrees with source metadata: {path} "
                    f"format={opened.format} size={opened.size} expected={expected_size}"
                )
            opened.verify()
    except (OSError, UnidentifiedImageError) as exc:
        raise MigrationError(f"Staged image is unreadable: {path}") from exc


def _build_records(
    source_root: Path,
    source_manifest_root: Path,
) -> tuple[
    list[dict[str, Any]],
    list[dict[str, Any]],
    list[dict[str, Any]],
    dict[str, dict[str, Any]],
    dict[str, str],
]:
    videos: list[dict[str, Any]] = []
    frames: list[dict[str, Any]] = []
    bbox_records: list[dict[str, Any]] = []
    source_payloads: dict[str, dict[str, Any]] = {}
    source_hashes: dict[str, str] = {}
    seen_video_ids: set[str] = set()
    seen_source_paths: set[str] = set()
    image_lookup: dict[tuple[str, int], dict[str, Any]] = {}
    canonical_by_source_image: dict[tuple[str, int], str] = {}

    for split, filename in SOURCE_SPECS:
        source_path = source_manifest_root / filename
        payload = _load_json(source_path)
        source_payloads[split] = payload
        source_hashes[split] = _sha256(source_path)
        categories = {int(row["id"]): str(row["name"]) for row in payload.get("categories", [])}
        videos_by_id = {int(row["id"]): row for row in payload.get("videos", [])}
        images_by_video: dict[int, list[dict[str, Any]]] = defaultdict(list)
        for image in payload.get("images", []):
            image_lookup[(split, int(image["id"]))] = image
            images_by_video[int(image["video_id"])].append(image)

        for source_video_id, source_video in sorted(videos_by_id.items()):
            sequence_name = str(source_video["name"]).replace("\\", "/").strip("/")
            source_parts = sequence_name.split("/")
            if len(source_parts) != 2 or not all(source_parts):
                raise MigrationError(f"Invalid BUSV sequence name: {split}/{sequence_name}")
            source_sequence_path = "/".join(source_parts)
            video_id = f"{DATASET_ID}__{_slug(split)}__{_slug(sequence_name)}"
            if video_id in EXCLUDED_VIDEO_IDS:
                continue
            if source_sequence_path in seen_source_paths:
                raise MigrationError(f"Duplicate BUSV sequence across splits: {source_sequence_path}")
            seen_source_paths.add(source_sequence_path)
            source_dir = source_root / "rawframes" / Path(*source_parts)
            if not source_dir.is_dir():
                raise MigrationError(f"Missing BUSV sequence directory: {source_dir}")
            if video_id in seen_video_ids:
                raise MigrationError(f"Duplicate canonical video_id: {video_id}")
            seen_video_ids.add(video_id)
            sequence_images = sorted(
                images_by_video.get(source_video_id, []),
                key=lambda row: (int(row["frame_id"]), str(row["file_name"])),
            )
            if not sequence_images:
                raise MigrationError(f"BUSV sequence has no images: {split}/{sequence_name}")
            source_frame_ids = [int(row["frame_id"]) for row in sequence_images]
            if source_frame_ids != list(range(len(source_frame_ids))):
                raise MigrationError(f"Non-contiguous source frame ids: {split}/{sequence_name}")
            dimensions = {(int(row["width"]), int(row["height"])) for row in sequence_images}
            if len(dimensions) != 1:
                raise MigrationError(f"Mixed sequence dimensions: {split}/{sequence_name}")
            width, height = dimensions.pop()
            sequence_digest = hashlib.sha256()
            for frame_index, image in enumerate(sequence_images):
                source_file_name = str(image["file_name"]).replace("\\", "/").strip("/")
                expected_file_name = f"{sequence_name}/{int(image['frame_id']):06d}.png"
                if source_file_name != expected_file_name:
                    raise MigrationError(
                        f"Unexpected source frame name: {source_file_name}; expected {expected_file_name}"
                    )
                source_image_path = source_root / "rawframes" / Path(source_file_name)
                if not source_image_path.is_file():
                    raise MigrationError(f"Missing BUSV frame: {source_image_path}")
                canonical_by_source_image[(split, int(image["id"]))] = video_id
                frames.append(
                    {
                        "video_id": video_id,
                        "frame_index": frame_index,
                        "source_frame_index": int(image["frame_id"]),
                        "timestamp_sec": None,
                        "path": f"data/raw/{DATASET_ID}/frames/{video_id}/{frame_index:06d}.png",
                        "source_image_id": int(image["id"]),
                    }
                )
            videos.append(
                {
                    "video_id": video_id,
                    "dataset": DATASET_ID,
                    "split": split,
                    "frame_dir": f"data/raw/{DATASET_ID}/frames/{video_id}",
                    "media_type": "frame_sequence",
                    "num_frames": len(sequence_images),
                    "width": width,
                    "height": height,
                    "fps": None,
                    "duration_sec": None,
                    "time_basis": "frame_index",
                    "timestamp_source": "unavailable",
                    "source_path": f"{SOURCE_MANIFEST_RELATIVE.as_posix()}/{filename}",
                    "source_sha256": source_hashes[split],
                    "source_hash_basis": "annotation_json",
                    "source_sequence": sequence_name,
                    "source_video_id": source_video_id,
                    "category": source_parts[0],
                    "bbox_policy": "normalized_v1",
                    "extraction_status": "complete",
                }
            )

    annotations_by_split = {
        split: payload.get("annotations", []) for split, payload in source_payloads.items()
    }
    category_by_split = {
        split: {int(row["id"]): str(row["name"]) for row in payload.get("categories", [])}
        for split, payload in source_payloads.items()
    }
    videos_by_split = {
        split: {int(row["id"]): row for row in payload.get("videos", [])}
        for split, payload in source_payloads.items()
    }
    for split, annotations in annotations_by_split.items():
        for annotation in annotations:
            annotation_id = int(annotation["id"])
            image_id = int(annotation["image_id"])
            source_image = image_lookup[(split, image_id)]
            source_video_id = int(annotation["video_id"])
            source_sequence = str(videos_by_split[split][source_video_id]["name"])
            video_id = f"{DATASET_ID}__{_slug(split)}__{_slug(source_sequence)}"
            if video_id in EXCLUDED_VIDEO_IDS:
                continue
            video_id = canonical_by_source_image[(split, image_id)]
            raw_bbox = list(annotation["bbox"])
            image_size = (int(source_image["width"]), int(source_image["height"]))
            normalized_bbox = _normalize_bbox(raw_bbox, image_size)
            if normalized_bbox is None:
                action = "filtered_zero_area_after_normalization"
                normalized_area = None
            else:
                raw_as_int = [int(value) for value in raw_bbox]
                action = "unchanged" if normalized_bbox == raw_as_int else "normalized"
                normalized_area = normalized_bbox[2] * normalized_bbox[3]
            bbox_records.append(
                {
                    "dataset": DATASET_ID,
                    "split": split,
                    "video_id": video_id,
                    "source_video_id": source_video_id,
                    "source_sequence": str(videos_by_split[split][source_video_id]["name"]),
                    "source_image_id": image_id,
                    "source_frame_index": int(source_image["frame_id"]),
                    "annotation_id": annotation_id,
                    "instance_id": int(annotation.get("instance_id", 0)),
                    "category": category_by_split[split].get(int(annotation["category_id"])),
                    "raw_bbox": raw_bbox,
                    "raw_area": annotation.get("area"),
                    "normalized_bbox": normalized_bbox,
                    "normalized_area": normalized_area,
                    "action": action,
                    "source": {
                        "path": f"{SOURCE_MANIFEST_RELATIVE.as_posix()}/{'imagenet_vid_train_15frames.json' if split == 'train' else 'imagenet_vid_val.json'}",
                        "selector": f"annotations[id={annotation_id}]",
                    },
                }
            )

    return videos, frames, bbox_records, source_payloads, source_hashes


def _copy_and_validate_stage(
    source_root: Path,
    stage_frames: Path,
    videos: list[dict[str, Any]],
    frames: list[dict[str, Any]],
) -> dict[str, str]:
    source_by_video = {row["video_id"]: row for row in videos}
    frame_by_video: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in frames:
        frame_by_video[row["video_id"]].append(row)
    sequence_hashes: dict[str, str] = {}
    copied = 0
    copied_bytes = 0
    for video_id, video in source_by_video.items():
        digest = hashlib.sha256()
        sequence_name = str(video["source_sequence"])
        source_dir = source_root / "rawframes" / Path(sequence_name)
        for row in sorted(frame_by_video[video_id], key=lambda item: item["frame_index"]):
            source_path = source_dir / f"{int(row['source_frame_index']):06d}.png"
            destination_path = stage_frames / video_id / f"{int(row['frame_index']):06d}.png"
            digest.update(f"{row['frame_index']:06d}.png\0".encode("ascii"))
            copied_bytes += _copy_with_hash(source_path, destination_path, digest)
            copied += 1
        sequence_hashes[video_id] = digest.hexdigest()
        if copied % 1000 == 0:
            print(f"copied {copied}/{len(frames)} frames", flush=True)

    actual_files = sorted(path for path in stage_frames.rglob("*.png") if path.is_file())
    if len(actual_files) != len(frames):
        raise MigrationError(
            f"Staged PNG count mismatch: actual={len(actual_files)} expected={len(frames)}"
        )
    expected_paths = {
        (stage_frames / row["video_id"] / f"{int(row['frame_index']):06d}.png").resolve()
        for row in frames
    }
    if {path.resolve() for path in actual_files} != expected_paths:
        raise MigrationError("Staged PNG path set does not match frame_index records")
    for video_id, video in source_by_video.items():
        rows = sorted(frame_by_video[video_id], key=lambda item: item["frame_index"])
        if len(rows) != video["num_frames"]:
            raise MigrationError(f"Staged frame count mismatch for {video_id}")
        sample_indices = {0, len(rows) - 1}
        if len(rows) > 2:
            sample_indices.add(len(rows) // 2)
        for index in sample_indices:
            path = stage_frames / video_id / f"{index:06d}.png"
            _verify_image(path, (int(video["width"]), int(video["height"])))
    return sequence_hashes


def _validate_bbox_records(bbox_records: list[dict[str, Any]]) -> dict[str, int]:
    counts = defaultdict(int)
    for row in bbox_records:
        action = str(row["action"])
        counts[action] += 1
        bbox = row["normalized_bbox"]
        if bbox is None:
            if action != "filtered_zero_area_after_normalization":
                raise MigrationError(f"Unexpected null normalized bbox: {row['annotation_id']}")
            continue
        x, y, width, height = bbox
        image_width, image_height = row["image_size"] if "image_size" in row else (None, None)
        if width <= 0 or height <= 0:
            raise MigrationError(f"Non-positive normalized bbox: {row['annotation_id']}")
    return dict(counts)


def migrate(repo_root: Path) -> dict[str, Any]:
    source_root = repo_root / "Ultrasound video dataset" / "BUSV"
    canonical_root = repo_root / "data" / "raw" / DATASET_ID
    destination_frames = canonical_root / "frames"
    if destination_frames.exists():
        raise MigrationError(f"Canonical destination already exists: {destination_frames}")
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "_" + uuid.uuid4().hex[:8]
    stage_root = repo_root / "data" / "raw" / ".staging" / DATASET_ID / run_id
    stage_frames = stage_root / "frames"
    manifest_root = repo_root / "data" / "manifests" / "frames_v1" / DATASET_ID
    annotation_root = repo_root / "data" / "annotations" / "benchmark_v1.4" / DATASET_ID
    run_root = manifest_root / "runs"
    started_at = datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
    try:
        source_manifest_root = repo_root / SOURCE_MANIFEST_RELATIVE
        videos, frames, bbox_records, _payloads, source_hashes = _build_records(
            source_root, source_manifest_root
        )
        bbox_counts = defaultdict(int)
        for row in bbox_records:
            bbox_counts[str(row["action"])] += 1
        sequence_hashes = _copy_and_validate_stage(source_root, stage_frames, videos, frames)
        for video in videos:
            video["frame_sequence_sha256"] = sequence_hashes[video["video_id"]]
        destination_frames.parent.mkdir(parents=True, exist_ok=True)
        stage_frames.replace(destination_frames)
        _atomic_write_jsonl(manifest_root / "videos.jsonl", videos)
        _atomic_write_jsonl(manifest_root / "frame_index.jsonl", frames)
        _atomic_write_jsonl(annotation_root / "bbox_annotations.jsonl", bbox_records)
        repair_policy = {
            "schema_version": 1,
            "policy_id": "busv_breastvid_bbox_normalized_v1",
            "dataset": DATASET_ID,
            "applies_to": "bbox_annotations.jsonl",
            "raw_annotations_modified": False,
            "steps": [
                "Interpret source bbox as [x, y, width, height] with endpoints x and x + width, y and y + height.",
                "Sort the two x endpoints and the two y endpoints so reverse mouse drags become positive rectangles.",
                "Clip the resulting rectangle to image bounds [0, width] x [0, height].",
                "Recompute width, height and area from the clipped rectangle.",
                "Filter only boxes whose normalized width or height is non-positive.",
            ],
            "counts": dict(bbox_counts),
            "source_json_sha256": source_hashes,
            "created_at": started_at,
        }
        _atomic_write_json(annotation_root / "bbox_repair_policy.json", repair_policy)
        inventory = {
            "schema_version": 1,
            "dataset": DATASET_ID,
            "status": "complete",
            "videos": len(videos),
            "frames": len(frames),
            "bbox_annotations_source": len(bbox_records),
            "bbox_annotations_normalized": bbox_counts.get("normalized", 0),
            "bbox_annotations_unchanged": bbox_counts.get("unchanged", 0),
            "bbox_annotations_filtered": bbox_counts.get("filtered_zero_area_after_normalization", 0),
            "excluded_videos": len(EXCLUDED_VIDEO_IDS),
            "excluded_video_ids": sorted(EXCLUDED_VIDEO_IDS),
            "frame_bytes": sum(path.stat().st_size for path in destination_frames.rglob("*.png")),
            "source_json_sha256": source_hashes,
            "frame_source": "Ultrasound video dataset/BUSV/rawframes",
            "license_note": "Source repository states non-commercial research/educational use; no local license file was found during migration.",
            "run_id": run_id,
            "created_at": started_at,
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
                    "promoted_to": f"data/raw/{DATASET_ID}/frames",
                    "videos": len(videos),
                    "frames": len(frames),
                    "bbox_counts": dict(bbox_counts),
                    "source_modified": False,
                    "raw_json_modified": False,
                    "images_copied": len(frames),
                }
            ],
        )
        return inventory
    except Exception as exc:
        failure = {
            "run_id": run_id,
            "dataset": DATASET_ID,
            "status": "failed",
            "started_at": started_at,
            "failed_at": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
            "stage_root": f"data/raw/.staging/{DATASET_ID}/{run_id}",
            "source_modified": False,
            "error": str(exc),
        }
        _atomic_write_json(run_root / f"migration_failed_{run_id}.json", failure)
        raise


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", type=Path, default=DEFAULT_REPO_ROOT)
    args = parser.parse_args()
    try:
        inventory = migrate(args.repo_root.resolve())
    except MigrationError as exc:
        print(f"BUSV migration failed: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(inventory, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
