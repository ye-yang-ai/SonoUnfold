"""Migrate Thyroid cine-clip clean frames and paired masks to data/raw."""

from __future__ import annotations

import argparse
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


DATASET_ID = "thyroid_cine_clip"
DEFAULT_REPO_ROOT = Path(__file__).resolve().parents[3]
NAME_RE = re.compile(
    r"^(?P<export_index>\d+)_annot-(?P<annot_id>.+)__frame-(?P<frame_num>\d+)\.png$"
)


class MigrationError(RuntimeError):
    pass


def _slug(value: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "_", value.casefold()).strip("_")
    return slug or "unnamed"


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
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


def _verify_png(path: Path, expected_size: tuple[int, int]) -> None:
    try:
        with Image.open(path) as image:
            if image.format != "PNG" or image.size != expected_size:
                raise MigrationError(
                    f"Invalid PNG/size: {path} format={image.format} size={image.size} expected={expected_size}"
                )
            image.verify()
    except (OSError, UnidentifiedImageError) as exc:
        raise MigrationError(f"Unreadable PNG: {path}") from exc


def _copy(source: Path, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, destination)


def _build_records(
    repo_root: Path,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, list[tuple[Path, Path]]], str]:
    dataset_root = repo_root / "Ultrasound video dataset" / "Thyroid Ultrasound Cine-clip"
    source_images = dataset_root / "processed_v1" / "images_clean"
    original_images = dataset_root / "exported" / "images"
    source_masks = dataset_root / "exported" / "masks"
    for path in (source_images, original_images, source_masks):
        if not path.is_dir():
            raise MigrationError(f"Missing source directory: {path}")

    image_paths = sorted(source_images.glob("*.png"))
    if not image_paths:
        raise MigrationError(f"No clean PNG frames found: {source_images}")
    grouped: dict[str, list[tuple[int, int, Path, Path, Path]]] = defaultdict(list)
    seen_pairs: set[tuple[str, int]] = set()
    inventory = hashlib.sha256()
    for clean_path in image_paths:
        match = NAME_RE.fullmatch(clean_path.name)
        if match is None:
            raise MigrationError(f"Unrecognized clean frame name: {clean_path.name}")
        annot_id = match.group("annot_id")
        source_frame_index = int(match.group("frame_num"))
        export_index = int(match.group("export_index"))
        pair = (annot_id, source_frame_index)
        if pair in seen_pairs:
            raise MigrationError(f"Duplicate annot/frame pair: {pair}")
        seen_pairs.add(pair)
        original_path = original_images / clean_path.name
        mask_path = source_masks / f"{clean_path.stem}_mask.png"
        if not original_path.is_file():
            raise MigrationError(f"Missing original source image: {original_path}")
        if not mask_path.is_file():
            raise MigrationError(f"Missing source mask: {mask_path}")
        with Image.open(clean_path) as image, Image.open(mask_path) as mask:
            if image.size != mask.size:
                raise MigrationError(f"Image/mask size mismatch: {clean_path.name}")
            if image.size != (1054, 802):
                raise MigrationError(f"Unexpected image size: {clean_path.name} {image.size}")
        inventory.update(f"{clean_path.name}\0{clean_path.stat().st_size}\0{mask_path.stat().st_size}\n".encode("utf-8"))
        grouped[annot_id].append((source_frame_index, export_index, clean_path, original_path, mask_path))

    videos: list[dict[str, Any]] = []
    frames: list[dict[str, Any]] = []
    copy_plan: dict[str, list[tuple[Path, Path]]] = {}
    for annot_id in sorted(grouped, key=str.casefold):
        items = sorted(grouped[annot_id], key=lambda item: (item[0], item[1]))
        video_id = f"{DATASET_ID}__annot_{_slug(annot_id)}"
        frame_pairs: list[tuple[Path, Path]] = []
        for frame_index, (source_frame_index, export_index, clean_path, original_path, mask_path) in enumerate(items):
            frame_path = f"data/raw/{DATASET_ID}/frames/{video_id}/{frame_index:06d}.png"
            canonical_mask_path = f"data/raw/{DATASET_ID}/masks/{video_id}/{frame_index:06d}.png"
            frames.append(
                {
                    "video_id": video_id,
                    "frame_index": frame_index,
                    "source_frame_index": source_frame_index,
                    "source_export_index": export_index,
                    "timestamp_sec": None,
                    "path": frame_path,
                    "mask_path": canonical_mask_path,
                    "source_image_path": str(clean_path.relative_to(repo_root)).replace("\\", "/"),
                    "source_original_image_path": str(original_path.relative_to(repo_root)).replace("\\", "/"),
                    "source_mask_path": str(mask_path.relative_to(repo_root)).replace("\\", "/"),
                    "frame_variant": "text_removed_v1",
                }
            )
            frame_pairs.append((clean_path, mask_path))
        copy_plan[video_id] = frame_pairs
        videos.append(
            {
                "video_id": video_id,
                "dataset": DATASET_ID,
                "split": "unassigned",
                "frame_dir": f"data/raw/{DATASET_ID}/frames/{video_id}",
                "mask_dir": f"data/raw/{DATASET_ID}/masks/{video_id}",
                "media_type": "frame_sequence",
                "num_frames": len(items),
                "width": 1054,
                "height": 802,
                "fps": None,
                "duration_sec": None,
                "time_basis": "frame_index",
                "timestamp_source": "unavailable",
                "source_path": "Ultrasound video dataset/Thyroid Ultrasound Cine-clip/exported/images",
                "source_mask_path": "Ultrasound video dataset/Thyroid Ultrasound Cine-clip/exported/masks",
                "source_image_variant": "processed_v1/images_clean",
                "source_hash_basis": "clean_frame_and_mask_inventory_path_size",
                "source_sha256": inventory.hexdigest(),
                "source_sequence": f"annot-{annot_id}",
                "source_frame_min": items[0][0],
                "source_frame_max": items[-1][0],
                "source_frames_contiguous": all(cur[0] == prev[0] + 1 for prev, cur in zip(items, items[1:])),
                "extraction_status": "complete",
            }
        )
    return videos, frames, copy_plan, inventory.hexdigest()


def _stage_and_validate(
    stage_root: Path,
    videos: list[dict[str, Any]],
    copy_plan: dict[str, list[tuple[Path, Path]]],
) -> dict[str, str]:
    sequence_hashes: dict[str, str] = {}
    total = sum(len(items) for items in copy_plan.values())
    copied = 0
    for video in videos:
        video_id = str(video["video_id"])
        digest = hashlib.sha256()
        for frame_index, (source_frame, source_mask) in enumerate(copy_plan[video_id]):
            frame_destination = stage_root / "frames" / video_id / f"{frame_index:06d}.png"
            mask_destination = stage_root / "masks" / video_id / f"{frame_index:06d}.png"
            _copy(source_frame, frame_destination)
            _copy(source_mask, mask_destination)
            _verify_png(frame_destination, (1054, 802))
            _verify_png(mask_destination, (1054, 802))
            digest.update(f"{frame_index:06d}.png\0".encode("ascii"))
            digest.update(frame_destination.read_bytes())
            digest.update(mask_destination.read_bytes())
            copied += 1
            if copied % 1000 == 0 or copied == total:
                print(f"staged {copied}/{total} frame-mask pairs", flush=True)
        sequence_hashes[video_id] = digest.hexdigest()

    actual_frames = sorted((stage_root / "frames").rglob("*.png"))
    actual_masks = sorted((stage_root / "masks").rglob("*.png"))
    if len(actual_frames) != total or len(actual_masks) != total:
        raise MigrationError(f"Staged count mismatch: frames={len(actual_frames)} masks={len(actual_masks)} expected={total}")
    return sequence_hashes


def migrate(repo_root: Path, dry_run: bool = False) -> dict[str, Any]:
    repo_root = repo_root.resolve()
    canonical_root = repo_root / "data" / "raw" / DATASET_ID
    if canonical_root.exists() and not dry_run:
        raise MigrationError(f"Canonical destination already exists: {canonical_root}")
    videos, frames, copy_plan, source_inventory_sha256 = _build_records(repo_root)
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "_" + uuid.uuid4().hex[:8]
    manifest_root = repo_root / "data" / "manifests" / "frames_v1" / DATASET_ID
    run_root = manifest_root / "runs"
    started_at = datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
    if dry_run:
        return {
            "dataset": DATASET_ID,
            "status": "dry_run",
            "run_id": run_id,
            "videos": len(videos),
            "frames": len(frames),
            "masks": len(frames),
            "source_inventory_sha256": source_inventory_sha256,
        }

    stage_root = repo_root / "data" / "raw" / ".staging" / DATASET_ID / run_id
    try:
        sequence_hashes = _stage_and_validate(stage_root, videos, copy_plan)
        for video in videos:
            video["frame_sequence_sha256"] = sequence_hashes[video["video_id"]]
        stage_root.replace(canonical_root)
        _atomic_write_jsonl(manifest_root / "videos.jsonl", videos)
        _atomic_write_jsonl(manifest_root / "frame_index.jsonl", frames)
        inventory = {
            "schema_version": 1,
            "dataset": DATASET_ID,
            "status": "complete",
            "run_id": run_id,
            "created_at": started_at,
            "videos": len(videos),
            "frames": len(frames),
            "masks": len(frames),
            "frame_variant": "text_removed_v1",
            "source_frame_root": "Ultrasound video dataset/Thyroid Ultrasound Cine-clip/processed_v1/images_clean",
            "source_mask_root": "Ultrasound video dataset/Thyroid Ultrasound Cine-clip/exported/masks",
            "source_inventory_sha256": source_inventory_sha256,
            "promoted_to": f"data/raw/{DATASET_ID}",
            "source_modified": False,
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
                    "masks": len(frames),
                    "frame_variant": "text_removed_v1",
                    "source_modified": False,
                }
            ],
        )
        return inventory
    except Exception as exc:
        run_root.mkdir(parents=True, exist_ok=True)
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
    args = parser.parse_args()
    try:
        result = migrate(args.repo_root, dry_run=args.dry_run)
    except MigrationError as exc:
        print(f"Thyroid migration failed: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
