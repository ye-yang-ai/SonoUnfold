"""Dry-run and migrate POCOVID POCUS media, frames, and sparse masks."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import shutil
import subprocess
import sys
import uuid
from collections import Counter, defaultdict
from datetime import datetime, timezone
from fractions import Fraction
from pathlib import Path
from typing import Any

from PIL import Image, UnidentifiedImageError

from common import (
    DATASET_ID,
    DEFAULT_REPO_ROOT,
    METADATA_SOURCE,
    PULSE_MANIFEST_SOURCE,
    PipelineError,
    atomic_write_json,
    atomic_write_jsonl,
    metadata_by_filename,
    pulselab_rows,
    read_jsonl,
    relative_posix,
    sha256_file,
    slug,
    source_selector,
    verify_public_sources,
)


VIDEO_EXTENSIONS = {".avi", ".gif", ".mov", ".mp4", ".mpeg"}
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}
MIN_SEQUENCE_FRAMES = 2


def _fraction(value: str | None) -> float | None:
    if not value or value in {"0/0", "N/A"}:
        return None
    try:
        result = float(Fraction(value))
    except (ValueError, ZeroDivisionError):
        return None
    return result if math.isfinite(result) and result > 0 else None


def _float(value: Any) -> float | None:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return result if math.isfinite(result) else None


def probe_video(path: Path, ffprobe: str) -> dict[str, Any]:
    command = [
        ffprobe,
        "-v",
        "error",
        "-select_streams",
        "v:0",
        "-show_entries",
        (
            "stream=codec_name,width,height,avg_frame_rate,r_frame_rate,duration,nb_frames:"
            "frame=best_effort_timestamp_time,pts_time"
        ),
        "-of",
        "json",
        str(path),
    ]
    completed = subprocess.run(command, capture_output=True, text=True, check=False)
    if completed.returncode != 0:
        raise PipelineError(f"ffprobe failed for {path}: {completed.stderr.strip()}")
    try:
        payload = json.loads(completed.stdout)
    except json.JSONDecodeError as exc:
        raise PipelineError(f"Invalid ffprobe JSON for {path}") from exc
    streams = payload.get("streams", [])
    if not streams:
        raise PipelineError(f"No video stream: {path}")
    stream = streams[0]
    frames = payload.get("frames", [])
    raw_timestamps = [
        _float(frame.get("best_effort_timestamp_time", frame.get("pts_time")))
        for frame in frames
    ]
    timestamp_reliable = bool(raw_timestamps) and all(value is not None for value in raw_timestamps)
    if timestamp_reliable:
        numeric = [float(value) for value in raw_timestamps if value is not None]
        timestamp_reliable = all(current > previous for previous, current in zip(numeric, numeric[1:]))
    else:
        numeric = []
    if timestamp_reliable:
        origin = numeric[0]
        timestamps: list[float | None] = [round(value - origin, 9) for value in numeric]
        time_basis = "timestamp"
        timestamp_source = "best_effort_timestamp_time"
    else:
        timestamps = [None] * len(frames)
        time_basis = "frame_index"
        timestamp_source = "unavailable_or_non_monotonic_pts"
    fps = _fraction(stream.get("avg_frame_rate")) or _fraction(stream.get("r_frame_rate"))
    duration = _float(stream.get("duration"))
    if duration is None and fps and frames:
        duration = len(frames) / fps
    return {
        "codec": str(stream.get("codec_name") or "unknown"),
        "width": int(stream["width"]),
        "height": int(stream["height"]),
        "fps": round(fps, 9) if fps else None,
        "duration_sec": round(duration, 9) if duration is not None else None,
        "num_frames": len(frames),
        "timestamps": timestamps,
        "time_basis": time_basis,
        "timestamp_source": timestamp_source,
        "source_pts_monotonic": timestamp_reliable,
    }


def _source_media(repo_root: Path) -> list[Path]:
    dataset_root = repo_root / "Ultrasound video dataset" / "POCOVID POCUS"
    roots = (dataset_root / "pocus_videos", dataset_root / "pocus_images")
    media: list[Path] = []
    for root in roots:
        if not root.is_dir():
            raise PipelineError(f"Missing source media directory: {root}")
        media.extend(path for path in root.rglob("*") if path.is_file())
    return sorted(media, key=lambda path: relative_posix(path, dataset_root).casefold())


def build_inventory(repo_root: Path) -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]]]:
    repo_root = repo_root.resolve()
    public_hashes = verify_public_sources(repo_root)
    dataset_root = repo_root / "Ultrasound video dataset" / "POCOVID POCUS"
    metadata = metadata_by_filename(repo_root)
    ffprobe = shutil.which("ffprobe")
    ffmpeg = shutil.which("ffmpeg")
    if not ffprobe or not ffmpeg:
        raise PipelineError("ffprobe and ffmpeg are required")
    samples: list[dict[str, Any]] = []
    excluded: list[dict[str, Any]] = []
    errors: list[dict[str, Any]] = []
    warnings: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    seen_stems: set[str] = set()
    label_counts: Counter[str] = Counter()
    probe_counts: Counter[str] = Counter()
    media_counts: Counter[str] = Counter()
    total_frames = 0
    for position, path in enumerate(_source_media(repo_root), 1):
        relative = relative_posix(path, dataset_root)
        extension = path.suffix.casefold()
        media_type = "video" if extension in VIDEO_EXTENSIONS else "image" if extension in IMAGE_EXTENSIONS else "unknown"
        if media_type == "unknown":
            errors.append({"code": "unsupported_media", "path": relative, "extension": extension})
            continue
        metadata_row = metadata.get(path.stem.casefold())
        if metadata_row is None:
            errors.append({"code": "missing_metadata", "path": relative, "stem": path.stem})
            continue
        seen_stems.add(path.stem.casefold())
        if metadata_row.get("InThisRepo", "").strip().casefold() != "yes":
            excluded.append(
                {
                    "path": relative,
                    "reason": "metadata_not_redistributable_or_not_used",
                    "in_this_repo": metadata_row.get("InThisRepo", ""),
                    "license": metadata_row.get("License", ""),
                    "current_location": metadata_row.get("Current location", ""),
                }
            )
            continue
        probe_group = "linear" if "linear" in {part.casefold() for part in path.parts} else "convex"
        video_id = f"{DATASET_ID}__{probe_group}__{slug(path.stem)}"
        if video_id in seen_ids:
            errors.append({"code": "duplicate_video_id", "video_id": video_id, "path": relative})
            continue
        seen_ids.add(video_id)
        if media_type == "video":
            try:
                media_info = probe_video(path, ffprobe)
            except PipelineError as exc:
                errors.append({"code": "unreadable_video", "path": relative, "message": str(exc)})
                continue
            if media_info["num_frames"] <= 0:
                errors.append({"code": "video_without_frames", "path": relative})
                continue
        else:
            try:
                with Image.open(path) as image:
                    width, height = image.size
                    image.verify()
            except (OSError, UnidentifiedImageError) as exc:
                errors.append({"code": "unreadable_image", "path": relative, "message": str(exc)})
                continue
            media_info = {
                "codec": extension.lstrip("."),
                "width": width,
                "height": height,
                "fps": None,
                "duration_sec": None,
                "num_frames": 1,
                "timestamps": [None],
                "time_basis": "frame_index",
                "timestamp_source": "not_applicable",
                "source_pts_monotonic": None,
            }
        if int(media_info["num_frames"]) < MIN_SEQUENCE_FRAMES:
            excluded.append(
                {
                    "path": relative,
                    "reason": "insufficient_sequence_length",
                    "source_media_type": media_type,
                    "num_frames": int(media_info["num_frames"]),
                    "minimum_frames": MIN_SEQUENCE_FRAMES,
                }
            )
            continue
        source_repo_path = relative_posix(path, repo_root)
        sample = {
            "video_id": video_id,
            "source_path": source_repo_path,
            "source_media_path": relative,
            "source_absolute_path": str(path),
            "source_sha256": sha256_file(path),
            "source_size_bytes": path.stat().st_size,
            "source_media_type": media_type,
            "probe_group": probe_group,
            "source_group": probe_group,
            "label": metadata_row.get("Label", "").strip(),
            "license": metadata_row.get("License", "").strip(),
            "license_url": metadata_row.get("LinkToLicense", "").strip(),
            "changes_made": metadata_row.get("ChangesMade", "").strip(),
            "metadata_record_index": int(metadata_row["_record_index"]),
            "metadata_physical_line_end": int(metadata_row["_physical_line_end"]),
            "label_uncertain": "label_uncertain" in relative.casefold(),
            **media_info,
        }
        samples.append(sample)
        total_frames += int(media_info["num_frames"])
        label_counts[sample["label"]] += 1
        probe_counts[probe_group] += 1
        media_counts[media_type] += 1
        if position % 25 == 0:
            print(f"inventoried {position} source media", flush=True)

    for key, row in metadata.items():
        if row.get("InThisRepo", "").strip().casefold() == "yes" and key not in seen_stems:
            warnings.append(
                {
                    "code": "metadata_media_missing",
                    "filename": row.get("Filename", ""),
                    "metadata_record_index": row.get("_record_index"),
                }
            )

    samples.sort(key=lambda row: str(row["video_id"]))
    sample_by_media = {str(row["source_media_path"]): row for row in samples}
    pulse_groups: dict[tuple[str, int, str, str], list[dict[str, Any]]] = defaultdict(list)
    unmatched_groups: set[tuple[str, int, str, str]] = set()
    for row in pulselab_rows(repo_root):
        media_path = str(row["resolved_media_path"])
        frame_index = int(row["resolved_frame_index"])
        feature = str(row.get("feature_type", "")).strip()
        status = str(row.get("status", "")).strip()
        key = (media_path, frame_index, feature, status)
        sample = sample_by_media.get(media_path)
        if sample is None:
            unresolved_reference = media_path or f"pulselab_prefix:{row['resolved_pulse_prefix']}"
            unmatched_groups.add((unresolved_reference, frame_index, feature, status))
            continue
        if frame_index < 0 or frame_index >= int(sample["num_frames"]):
            errors.append(
                {
                    "code": "pulselab_frame_out_of_range",
                    "media_path": media_path,
                    "frame_index": frame_index,
                    "num_frames": sample["num_frames"],
                    "feature_type": feature,
                }
            )
            continue
        pulse_groups[key].append(row)
    mask_groups = {key: rows for key, rows in pulse_groups.items() if key[3] == "ok"}
    feature_only_groups = {key: rows for key, rows in pulse_groups.items() if key[3] == "no_gt_positive"}
    for key, rows in mask_groups.items():
        hashes: set[str] = set()
        for row in rows:
            source_mask_text = str(row.get("mask_png_path", "")).strip()
            source_mask = dataset_root / source_mask_text
            if not source_mask_text or not source_mask.is_file():
                errors.append({"code": "missing_pulselab_mask", "key": list(key), "source": source_mask_text})
                continue
            hashes.add(sha256_file(source_mask))
        if len(hashes) > 1:
            errors.append({"code": "inconsistent_duplicate_masks", "key": list(key), "hashes": sorted(hashes)})
    report = {
        "schema_version": 1,
        "dataset": DATASET_ID,
        "status": "ready" if not errors else "blocked",
        "source_media": len(samples) + len(excluded),
        "included_samples": len(samples),
        "excluded_samples": len(excluded),
        "videos": media_counts["video"],
        "images": media_counts["image"],
        "expected_frames": total_frames,
        "expected_masks": len(mask_groups),
        "pulselab_feature_only_records": len(feature_only_groups),
        "pulselab_unmatched_unique_records": len(unmatched_groups),
        "labels": dict(sorted(label_counts.items())),
        "probes": dict(sorted(probe_counts.items())),
        "public_source_sha256": public_hashes,
        "errors": len(errors),
        "warnings": len(warnings),
    }
    return report, samples, excluded + warnings + [
        {
            "reason": "pulselab_media_unavailable",
            "media_path": key[0],
            "frame_index": key[1],
            "feature_type": key[2],
            "status": key[3],
        }
        for key in sorted(unmatched_groups)
    ] + errors


def _extract_video(source: Path, destination: Path, ffmpeg: str) -> None:
    destination.mkdir(parents=True, exist_ok=False)
    output_pattern = destination / "%06d.png"
    command = [
        ffmpeg,
        "-hide_banner",
        "-loglevel",
        "error",
        "-nostdin",
        "-i",
        str(source),
        "-map",
        "0:v:0",
        "-fps_mode",
        "passthrough",
        "-start_number",
        "0",
        str(output_pattern),
    ]
    completed = subprocess.run(command, capture_output=True, text=True, check=False)
    if completed.returncode != 0:
        raise PipelineError(f"ffmpeg failed for {source}: {completed.stderr.strip()}")


def _convert_image(source: Path, destination: Path) -> None:
    destination.mkdir(parents=True, exist_ok=False)
    with Image.open(source) as image:
        image.load()
        image.save(destination / "000000.png", format="PNG")


def _validate_sequence(directory: Path, expected_count: int, expected_size: tuple[int, int]) -> str:
    frames = sorted(directory.glob("*.png"))
    expected_names = [f"{index:06d}.png" for index in range(expected_count)]
    if [path.name for path in frames] != expected_names:
        raise PipelineError(f"Non-contiguous frame sequence: {directory}")
    digest = hashlib.sha256()
    for path in frames:
        try:
            with Image.open(path) as image:
                if image.format != "PNG" or image.size != expected_size:
                    raise PipelineError(
                        f"Frame format/size mismatch: {path} format={image.format} size={image.size}"
                    )
        except (OSError, UnidentifiedImageError) as exc:
            raise PipelineError(f"Unreadable staged frame: {path}") from exc
        digest.update(path.name.encode("ascii"))
        digest.update(b"\0")
        digest.update(path.read_bytes())
    return digest.hexdigest()


def _build_masks(
    repo_root: Path,
    stage_root: Path,
    samples: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], dict[tuple[str, int], str]]:
    dataset_root = repo_root / "Ultrasound video dataset" / "POCOVID POCUS"
    sample_by_media = {str(row["source_media_path"]): row for row in samples}
    grouped: dict[tuple[str, int, str], list[dict[str, Any]]] = defaultdict(list)
    for row in pulselab_rows(repo_root):
        if str(row.get("status", "")) != "ok":
            continue
        media_path = str(row["resolved_media_path"])
        frame_index = int(row["resolved_frame_index"])
        sample = sample_by_media.get(media_path)
        if sample is None or frame_index < 0 or frame_index >= int(sample["num_frames"]):
            continue
        grouped[(media_path, frame_index, str(row.get("feature_type", "")).strip())].append(row)
    annotations: list[dict[str, Any]] = []
    frame_mask_paths: dict[tuple[str, int], str] = {}
    for (media_path, frame_index, feature_type), rows in sorted(grouped.items()):
        sample = sample_by_media[media_path]
        source_masks = [
            dataset_root / str(row.get("mask_png_path", ""))
            for row in rows
            if str(row.get("mask_png_path", "")).strip()
        ]
        if not source_masks or any(not path.is_file() for path in source_masks):
            raise PipelineError(f"Missing source mask for {(media_path, frame_index, feature_type)}")
        hashes = {sha256_file(path) for path in source_masks}
        if len(hashes) != 1:
            raise PipelineError(f"Duplicate source masks differ for {(media_path, frame_index, feature_type)}")
        source_mask = source_masks[0]
        video_id = str(sample["video_id"])
        target_frame = stage_root / "frames" / video_id / f"{frame_index:06d}.png"
        with Image.open(target_frame) as frame:
            target_size = frame.size
        with Image.open(source_mask) as mask:
            source_size = mask.size
            binary = mask.convert("L").point(lambda value: 255 if value > 0 else 0)
            transformed = binary.resize(target_size, Image.Resampling.NEAREST)
        histogram = transformed.histogram()
        if any(histogram[value] for value in range(1, 255)):
            raise PipelineError(f"Non-binary transformed mask: {source_mask}")
        canonical_relative = f"data/raw/{DATASET_ID}/masks/{video_id}/{frame_index:06d}.png"
        target_mask = stage_root / "masks" / video_id / f"{frame_index:06d}.png"
        target_mask.parent.mkdir(parents=True, exist_ok=True)
        transformed.save(target_mask, format="PNG")
        frame_mask_paths[(video_id, frame_index)] = canonical_relative
        source_rows = [int(row["_record_index"]) for row in rows]
        annotations.append(
            {
                "annotation_id": f"{video_id}__pulselab__{slug(feature_type)}__f{frame_index}",
                "video_id": video_id,
                "frame_index": frame_index,
                "feature_type": feature_type,
                "feature_exist": int(rows[0].get("feature_exist", "0") or 0),
                "gt_nonempty": bool(int(rows[0].get("gt_nonempty", "0") or 0)),
                "mask_path": canonical_relative,
                "mask_encoding": "binary_png_0_255",
                "canonical_size": [target_size[0], target_size[1]],
                "source_mask_size": [source_size[0], source_size[1]],
                "transform": {
                    "operation": "resize_to_canonical_frame",
                    "interpolation": "nearest",
                    "crop": None,
                },
                "source_mask_sha256": next(iter(hashes)),
                "source": {
                    "file": PULSE_MANIFEST_SOURCE.as_posix(),
                    "selectors": [source_selector(row, "mask_png_path") for row in rows],
                    "source_rows": source_rows,
                    "original_mask_paths": sorted(
                        {str(row.get("mask_png_path", "")) for row in rows}
                    ),
                },
            }
        )
    return annotations, frame_mask_paths


def run_dry_run(repo_root: Path, write_report: bool = True) -> dict[str, Any]:
    report, _samples, details = build_inventory(repo_root)
    if write_report:
        run_root = repo_root / "data" / "manifests" / "frames_v1" / DATASET_ID / "runs"
        atomic_write_json(run_root / "dry_run.json", report)
        atomic_write_jsonl(run_root / "dry_run_details.jsonl", details)
    return report


def prune_ineligible_existing(repo_root: Path) -> dict[str, Any]:
    repo_root = repo_root.resolve()
    canonical_root = (repo_root / "data" / "raw" / DATASET_ID).resolve()
    manifest_root = repo_root / "data" / "manifests" / "frames_v1" / DATASET_ID
    annotation_root = repo_root / "data" / "annotations" / "benchmark_v1.4" / DATASET_ID
    videos_path = manifest_root / "videos.jsonl"
    frames_path = manifest_root / "frame_index.jsonl"
    masks_path = annotation_root / "mask_annotations.jsonl"
    videos = read_jsonl(videos_path)
    frames = read_jsonl(frames_path)
    masks = read_jsonl(masks_path)
    removed = [row for row in videos if int(row["num_frames"]) < MIN_SEQUENCE_FRAMES]
    if not removed:
        return {
            "schema_version": 1,
            "dataset": DATASET_ID,
            "status": "complete",
            "removed_samples": 0,
            "minimum_frames": MIN_SEQUENCE_FRAMES,
        }

    canonical_root.relative_to(repo_root)
    removed_ids = {str(row["video_id"]) for row in removed}
    delete_targets: list[Path] = []
    for row in removed:
        video_id = str(row["video_id"])
        frame_dir = (repo_root / str(row["frame_dir"])).resolve()
        expected_frame_dir = (canonical_root / "frames" / video_id).resolve()
        if frame_dir != expected_frame_dir or frame_dir.parent != (canonical_root / "frames").resolve():
            raise PipelineError(f"Unsafe frame directory for pruning: {frame_dir}")
        if not frame_dir.is_dir() or frame_dir.is_symlink():
            raise PipelineError(f"Missing or linked frame directory for pruning: {frame_dir}")
        actual_frames = list(frame_dir.glob("*.png"))
        if len(actual_frames) != int(row["num_frames"]):
            raise PipelineError(
                f"Frame count changed before pruning: {video_id} expected={row['num_frames']} actual={len(actual_frames)}"
            )
        delete_targets.append(frame_dir)
        mask_dir_text = row.get("mask_dir")
        if mask_dir_text:
            mask_dir = (repo_root / str(mask_dir_text)).resolve()
            expected_mask_dir = (canonical_root / "masks" / video_id).resolve()
            if mask_dir != expected_mask_dir or mask_dir.parent != (canonical_root / "masks").resolve():
                raise PipelineError(f"Unsafe mask directory for pruning: {mask_dir}")
            if mask_dir.exists():
                if not mask_dir.is_dir() or mask_dir.is_symlink():
                    raise PipelineError(f"Invalid mask directory for pruning: {mask_dir}")
                delete_targets.append(mask_dir)

    kept_videos = [row for row in videos if str(row["video_id"]) not in removed_ids]
    kept_frames = [row for row in frames if str(row["video_id"]) not in removed_ids]
    kept_masks = [row for row in masks if str(row["video_id"]) not in removed_ids]
    atomic_write_jsonl(videos_path, kept_videos)
    atomic_write_jsonl(frames_path, kept_frames)
    atomic_write_jsonl(masks_path, kept_masks)
    for target in delete_targets:
        target.resolve().relative_to(canonical_root)
        shutil.rmtree(target)

    report = {
        "schema_version": 1,
        "dataset": DATASET_ID,
        "status": "complete",
        "minimum_frames": MIN_SEQUENCE_FRAMES,
        "removed_samples": len(removed),
        "removed_frames": len(frames) - len(kept_frames),
        "removed_masks": len(masks) - len(kept_masks),
        "remaining_samples": len(kept_videos),
        "remaining_frames": len(kept_frames),
        "remaining_masks": len(kept_masks),
        "removed_video_ids": sorted(removed_ids),
        "deleted_directories": [relative_posix(path, repo_root) for path in delete_targets],
        "completed_at": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
    }
    inventory_path = manifest_root / "runs" / "inventory.json"
    if inventory_path.is_file():
        inventory = json.loads(inventory_path.read_text(encoding="utf-8"))
        inventory.update(
            {
                "samples": len(kept_videos),
                "videos": sum(row.get("source_media_type") == "video" for row in kept_videos),
                "images": sum(row.get("source_media_type") == "image" for row in kept_videos),
                "frames": len(kept_frames),
                "masks": len(kept_masks),
                "minimum_frames": MIN_SEQUENCE_FRAMES,
                "cleanup_report": f"data/manifests/frames_v1/{DATASET_ID}/runs/single_frame_cleanup.json",
                "cleanup_applied_at": report["completed_at"],
            }
        )
        atomic_write_json(inventory_path, inventory)
    atomic_write_json(manifest_root / "runs" / "single_frame_cleanup.json", report)
    return report


def migrate(repo_root: Path) -> dict[str, Any]:
    repo_root = repo_root.resolve()
    canonical_root = repo_root / "data" / "raw" / DATASET_ID
    if canonical_root.exists():
        raise PipelineError(f"Canonical destination already exists: {canonical_root}")
    report, samples, details = build_inventory(repo_root)
    run_root = repo_root / "data" / "manifests" / "frames_v1" / DATASET_ID / "runs"
    atomic_write_json(run_root / "dry_run.json", report)
    atomic_write_jsonl(run_root / "dry_run_details.jsonl", details)
    if report["status"] != "ready":
        raise PipelineError(f"Dry run reported {report['errors']} blocking errors")
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "_" + uuid.uuid4().hex[:8]
    started_at = datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
    stage_root = repo_root / "data" / "raw" / ".staging" / DATASET_ID / run_id
    ffmpeg = shutil.which("ffmpeg")
    assert ffmpeg is not None
    videos: list[dict[str, Any]] = []
    frames: list[dict[str, Any]] = []
    source_hashes_before = {str(row["source_path"]): str(row["source_sha256"]) for row in samples}
    try:
        sequence_hashes: dict[str, str] = {}
        for number, sample in enumerate(samples, 1):
            video_id = str(sample["video_id"])
            source = Path(str(sample["source_absolute_path"]))
            destination = stage_root / "frames" / video_id
            if sample["source_media_type"] == "video":
                _extract_video(source, destination, ffmpeg)
            else:
                _convert_image(source, destination)
            sequence_hashes[video_id] = _validate_sequence(
                destination,
                int(sample["num_frames"]),
                (int(sample["width"]), int(sample["height"])),
            )
            print(
                f"staged {number}/{len(samples)} samples: {video_id} ({sample['num_frames']} frames)",
                flush=True,
            )
        mask_annotations, frame_mask_paths = _build_masks(repo_root, stage_root, samples)
        masks_by_video = Counter(row["video_id"] for row in mask_annotations)
        for sample in samples:
            video_id = str(sample["video_id"])
            video_record: dict[str, Any] = {
                "video_id": video_id,
                "dataset": DATASET_ID,
                "split": "unassigned",
                "frame_dir": f"data/raw/{DATASET_ID}/frames/{video_id}",
                "mask_dir": f"data/raw/{DATASET_ID}/masks/{video_id}" if masks_by_video[video_id] else None,
                "media_type": "frame_sequence",
                "source_media_type": sample["source_media_type"],
                "num_frames": sample["num_frames"],
                "num_masks": masks_by_video[video_id],
                "width": sample["width"],
                "height": sample["height"],
                "fps": sample["fps"],
                "duration_sec": sample["duration_sec"],
                "time_basis": sample["time_basis"],
                "timestamp_source": sample["timestamp_source"],
                "source_pts_monotonic": sample["source_pts_monotonic"],
                "source_path": sample["source_path"],
                "source_sha256": sample["source_sha256"],
                "source_size_bytes": sample["source_size_bytes"],
                "source_group": sample["source_group"],
                "probe_group": sample["probe_group"],
                "label": sample["label"],
                "label_uncertain": sample["label_uncertain"],
                "license": sample["license"],
                "license_url": sample["license_url"],
                "changes_made": sample["changes_made"],
                "source_metadata": {
                    "file": METADATA_SOURCE.as_posix(),
                    "selector": (
                        f"csv_record={sample['metadata_record_index']}; "
                        f"physical_line_end={sample['metadata_physical_line_end']}; column=Filename"
                    ),
                },
                "codec": sample["codec"],
                "frame_sequence_sha256": sequence_hashes[video_id],
                "extraction_status": "complete",
            }
            videos.append(video_record)
            for frame_index in range(int(sample["num_frames"])):
                frame_record: dict[str, Any] = {
                    "video_id": video_id,
                    "frame_index": frame_index,
                    "source_frame_index": frame_index,
                    "timestamp_sec": sample["timestamps"][frame_index],
                    "path": f"data/raw/{DATASET_ID}/frames/{video_id}/{frame_index:06d}.png",
                }
                mask_path = frame_mask_paths.get((video_id, frame_index))
                if mask_path:
                    frame_record["mask_path"] = mask_path
                frames.append(frame_record)
        source_hashes_after = {
            str(row["source_path"]): sha256_file(Path(str(row["source_absolute_path"])))
            for row in samples
        }
        if source_hashes_after != source_hashes_before:
            raise PipelineError("One or more source media files changed during migration")
        stage_root.replace(canonical_root)
        manifest_root = repo_root / "data" / "manifests" / "frames_v1" / DATASET_ID
        annotation_root = repo_root / "data" / "annotations" / "benchmark_v1.4" / DATASET_ID
        atomic_write_jsonl(manifest_root / "videos.jsonl", videos)
        atomic_write_jsonl(manifest_root / "frame_index.jsonl", frames)
        atomic_write_jsonl(annotation_root / "mask_annotations.jsonl", mask_annotations)
        inventory = {
            "schema_version": 1,
            "dataset": DATASET_ID,
            "status": "complete",
            "run_id": run_id,
            "created_at": started_at,
            "samples": len(videos),
            "videos": sum(row["source_media_type"] == "video" for row in videos),
            "images": sum(row["source_media_type"] == "image" for row in videos),
            "frames": len(frames),
            "masks": len(mask_annotations),
            "promoted_to": f"data/raw/{DATASET_ID}",
            "source_modified": False,
        }
        atomic_write_json(run_root / "inventory.json", inventory)
        atomic_write_jsonl(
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
                    "samples": len(videos),
                    "frames": len(frames),
                    "masks": len(mask_annotations),
                    "source_modified": False,
                    "ffmpeg": ffmpeg,
                }
            ],
        )
        return inventory
    except Exception as exc:
        atomic_write_json(
            run_root / f"migration_failed_{run_id}.json",
            {
                "run_id": run_id,
                "dataset": DATASET_ID,
                "status": "failed",
                "started_at": started_at,
                "failed_at": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
                "stage_root": relative_posix(stage_root, repo_root),
                "source_modified": False,
                "error": str(exc),
            },
        )
        raise


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", type=Path, default=DEFAULT_REPO_ROOT)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument(
        "--prune-ineligible-existing",
        action="store_true",
        help="Remove existing canonical samples with fewer than the required number of frames.",
    )
    args = parser.parse_args()
    try:
        if args.dry_run and args.prune_ineligible_existing:
            raise PipelineError("--dry-run and --prune-ineligible-existing are mutually exclusive")
        if args.dry_run:
            result = run_dry_run(args.repo_root.resolve())
        elif args.prune_ineligible_existing:
            result = prune_ineligible_existing(args.repo_root.resolve())
        else:
            result = migrate(args.repo_root.resolve())
    except PipelineError as exc:
        print(f"POCOVID POCUS migration failed: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
